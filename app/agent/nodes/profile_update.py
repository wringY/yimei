"""Profile update node: triggers async Celery task for profile + memory sync."""

from app.agent.state import AgentState
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


async def profile_update_node(state: AgentState) -> dict:
    """异步触发画像更新（发 Celery 任务，不阻塞对话）。

    传递对话内容和 reflection 级别给 Celery worker，由 worker 完成：
    - 情节记忆写入
    - 程序记忆计数更新
    - 对话历史持久化
    - Lead Score 重算
    """
    try:
        customer_id = state.get("customer_id")
        if not customer_id:
            return {}

        # 提取最后一条用户消息和助手回答
        messages = state.get("messages", [])
        user_message = ""
        assistant_message = ""
        if messages:
            last = messages[-1]
            last_class = getattr(last, "__class__", None)
            last_class_name = last_class.__name__ if last_class else ""
            if last_class_name == "AIMessage":
                assistant_message = last.content or ""
                if len(messages) >= 2:
                    user_message = messages[-2].content or ""
            else:
                user_message = last.content or ""

        reflection_level = state.get("reflection_level", 1)
        intent = state.get("intent", "")

        logger.info(
            "profile_update_queued",
            customer_id=customer_id,
            session_id=state["session_id"],
            reflection_level=reflection_level,
        )

        # 发 Celery 任务（不阻塞对话响应）
        from worker.tasks.profile_sync import sync_profile_task

        sync_profile_task.delay(
            customer_id=customer_id,
            session_id=state["session_id"],
            user_message=user_message,
            assistant_message=assistant_message,
            intent=intent,
            reflection_level=reflection_level,
        )
        return {}
    except Exception as e:
        logger.warning("profile_update_node_failed", error=str(e))
        return {}
