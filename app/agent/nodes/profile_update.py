"""Profile update node: Celery stub for async customer profile sync."""

from app.agent.state import AgentState
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


async def profile_update_node(state: AgentState) -> dict:
    """异步触发画像更新（发 Celery 任务，不阻塞对话）。"""
    try:
        customer_id = state.get("customer_id")
        if not customer_id:
            return {}
        # 发 Celery 任务（Plan 6 实现；此处为 stub 占位）
        logger.info(
            "profile_update_queued",
            customer_id=customer_id,
            session_id=state["session_id"],
            reflection_level=state.get("reflection_level", 1),
        )
        # from worker.tasks.profile_sync import sync_profile_task
        # sync_profile_task.delay(customer_id, state["session_id"])
        return {}
    except Exception as e:
        logger.warning("profile_update_node_failed", error=str(e))
        return {}
