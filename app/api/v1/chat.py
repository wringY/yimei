"""SSE chat stream API for the medical aesthetics platform agent.

手动编排 LangGraph 节点以实现真实流式输出（llm.astream）。
compiled_graph 保留用于非流式场景与测试。
"""

import json
import uuid
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.deps import require_jwt
from app.agent.state import make_initial_state
from app.agent.nodes.intent import intent_node
from app.agent.nodes.memory_load import memory_load_node
from app.agent.nodes.query_rewrite import query_rewrite_node
from app.agent.nodes.retrieval import retrieval_node
from app.agent.nodes.reasoning import reasoning_node
from app.agent.nodes.generate import stream_generate
from app.agent.nodes.profile_update import profile_update_node
from langchain_core.messages import AIMessage
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


async def _stream_agent_response(
    request: Request,
    session_id: str,
    user_id: str,
    message: str,
    customer_id: int | None,
):
    """手动编排 Agent 节点 + 真实流式 LLM 输出。"""
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.memory.manager import build_memory_manager

    state = make_initial_state(session_id, user_id, message, customer_id)
    retriever = getattr(request.app.state, "retriever", None)

    try:
        # 为本请求创建请求级 db session + MemoryManager
        async with AsyncSessionLocal() as db:
            memory_manager = await build_memory_manager(db)

            # 1. 意图识别
            state.update(await intent_node(state))
            # 2. Query 改写（口语化 → 检索友好关键词）
            state.update(await query_rewrite_node(state))
            # 3. 记忆加载（含 lead_score 注入）
            state.update(await memory_load_node(state, memory_manager))
            # 4. GraphRAG 检索（使用改写后的 query）
            if retriever:
                state.update(await retrieval_node(state, retriever))
            # 5. 三级推理
            state.update(await reasoning_node(state))

        # 5. 真实流式生成（db session 已释放，不阻塞）
        full_content = ""
        async for token in stream_generate(state):
            # 检测客户端是否已断开，避免继续生成浪费 token
            if await request.is_disconnected():
                logger.info(
                    "client_disconnected",
                    session_id=session_id,
                    generated_chars=len(full_content),
                )
                break
            full_content += token
            chunk = json.dumps({"token": token}, ensure_ascii=False)
            yield f"data: {chunk}\n\n"

        # 把完整回答塞回 state，供 profile_update 使用
        state["messages"] = list(state.get("messages", [])) + [AIMessage(content=full_content)]
        state["generated_tokens"] = [full_content]

        # 6. 异步触发画像/记忆更新（发 Celery 任务，不阻塞）
        await profile_update_node(state)

        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error("chat_stream_error", error=str(e))
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"


@router.get("/stream")
async def chat_stream(
    request: Request,
    message: str = Query(..., max_length=5000, description="用户消息（最长 5000 字符）"),
    session_id: str = Query(default_factory=lambda: str(uuid.uuid4())),
    customer_id: int | None = Query(default=None),
    user: dict = Depends(require_jwt),
):
    """SSE 流式对话接口。

    Returns server-sent events with each token as:
        data: {"token": "..."}\n\n
    Terminated with:
        data: [DONE]\n\n
    """
    return StreamingResponse(
        _stream_agent_response(request, session_id, user["sub"], message, customer_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
