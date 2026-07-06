"""SSE chat stream API for the medical aesthetics platform agent."""

import json
import uuid
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from app.api.deps import require_jwt
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


async def _stream_agent_response(
    session_id: str,
    user_id: str,
    message: str,
    customer_id: int | None,
):
    """执行 Agent 图并以 SSE 格式流式输出。"""
    try:
        # 延迟导入避免循环依赖
        from app.agent.state import make_initial_state
        from app.agent.graph import build_graph
        from app.services.graphrag.retriever import HybridRetriever
        from app.infrastructure.clients import get_milvus_client, get_neo4j_driver
        from app.services.graphrag.vector_search import VectorSearchService
        from app.services.graphrag.graph_traversal import GraphTraversalService

        # 此处简化：每次请求新建 services（生产中可注入单例）
        milvus = get_milvus_client()
        neo4j = get_neo4j_driver()

        vector_svc = VectorSearchService(milvus)
        graph_svc = GraphTraversalService(neo4j)
        retriever = HybridRetriever(vector_svc, graph_svc)

        state = make_initial_state(session_id, user_id, message, customer_id)
        graph = build_graph(None, retriever)  # memory_manager 在 Plan 3 集成

        final_state = await graph.ainvoke(state)
        content = final_state.get("generated_tokens", [""])[0]

        # 模拟流式输出（按句子分块）
        sentences = content.split("。")
        for sentence in sentences:
            if sentence.strip():
                chunk = json.dumps({"token": sentence + "。"}, ensure_ascii=False)
                yield f"data: {chunk}\n\n"

        yield "data: [DONE]\n\n"
    except Exception as e:
        logger.error("chat_stream_error", error=str(e))
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"


@router.get("/stream")
async def chat_stream(
    message: str = Query(..., description="用户消息"),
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
        _stream_agent_response(session_id, user["sub"], message, customer_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
