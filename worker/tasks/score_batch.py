import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="worker.tasks.score_batch.batch_score_task",
    bind=True,
    max_retries=2,
)
def batch_score_task(self):
    """批量重算所有活跃客户的 Lead Score。"""
    try:
        asyncio.run(_batch_score())
    except Exception as exc:
        logger.error("batch_score_failed", error=str(exc))
        raise self.retry(exc=exc)


async def _batch_score():
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.repositories.mysql.models import Customer
    from app.services.lead_score.model import get_lead_score_model
    from sqlalchemy import select

    model = get_lead_score_model()
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Customer).where(Customer.is_active == True))
        customers = result.scalars().all()
        updated = 0
        for c in customers:
            score, cluster = model.predict(
                {
                    "session_count": 0,
                    "price_inquiry_count": 0,
                    "budget_tier": 0,
                    "active_days": 0,
                    "intent_keyword_count": 0,
                }
            )
            c.lead_score = float(score)
            c.cluster = cluster
            updated += 1
        await db.commit()
    logger.info("batch_score_done", updated=updated)
