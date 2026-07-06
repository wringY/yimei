"""SSE chat stream API for the medical aesthetics platform agent."""

import json
import uuid
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.api.deps import require_jwt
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
    """执行 Agent 图并以 SSE 格式流式输出。"""
    try:
        from app.agent.state import make_initial_state

        state = make_initial_state(session_id, user_id, message, customer_id)
        graph = request.app.state.compiled_graph

        final_state = await graph.ainvoke(state)
        tokens = final_state.get("generated_tokens") or [""]
        content = tokens[0]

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
    request: Request,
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
        _stream_agent_response(request, session_id, user["sub"], message, customer_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
