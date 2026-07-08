"""Batch follow-up script generation task.

定时为待跟进记录批量生成/刷新个性化话术（Celery Beat 调度）。
"""

import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="worker.tasks.script_generation.generate_scripts_task",
    bind=True,
    max_retries=2,
    default_retry_delay=60,
)
def generate_scripts_task(self, limit: int = 50):
    """为 pending 状态的跟进记录批量生成个性化话术。"""
    try:
        asyncio.run(_generate_scripts(limit))
    except Exception as exc:
        logger.error("generate_scripts_failed", error=str(exc))
        raise self.retry(exc=exc)


async def _generate_scripts(limit: int):
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.repositories.mysql.models import CrmFollowup
    from app.services.crm.script_generator import generate_followup_script
    from sqlalchemy import select

    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(CrmFollowup)
            .where(CrmFollowup.status == "pending")
            .order_by(CrmFollowup.scheduled_at.asc())
            .limit(limit)
        )
        pending = result.scalars().all()

        generated = 0
        for followup in pending:
            try:
                # 根据 action 映射 scenario
                scenario = _map_action_to_scenario(followup.action)
                script = await generate_followup_script(
                    customer_id=followup.customer_id,
                    scenario=scenario,
                )
                followup.script = script
                generated += 1
            except Exception as e:
                logger.warning(
                    "script_gen_single_failed",
                    followup_id=followup.id,
                    error=str(e),
                )
        await db.commit()

    logger.info("scripts_generated", count=generated, total=len(pending))


def _map_action_to_scenario(action: str) -> str:
    """把跟进动作映射到话术生成场景。"""
    mapping = {
        "immediate_call": "immediate_call",
        "recommend_entry_project": "recommend_entry_project",
        "content_nurture": "content_nurture",
        "reactivation_campaign": "reactivation_campaign",
        "follow_up": "post_consultation",
    }
    return mapping.get(action, "post_consultation")
