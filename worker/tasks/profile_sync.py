import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="worker.tasks.profile_sync.sync_profile_task",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def sync_profile_task(self, customer_id: int, session_id: str):
    """对话结束后异步更新客户画像和记忆评分。"""
    try:
        asyncio.run(_sync_profile(customer_id, session_id))
    except Exception as exc:
        logger.error("profile_sync_failed", customer_id=customer_id, error=str(exc))
        raise self.retry(exc=exc)


async def _sync_profile(customer_id: int, session_id: str):
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.lead_score.model import get_lead_score_model
    from app.services.lead_score.trainer import FeatureExtractor
    from app.repositories.redis.client import RedisClient

    redis = RedisClient()
    procedural_data = await redis.hgetall(f"proc_mem:{customer_id}")

    async with AsyncSessionLocal() as db:
        from sqlalchemy import select
        from app.repositories.mysql.models import Customer

        result = await db.execute(select(Customer).where(Customer.id == customer_id))
        customer = result.scalar_one_or_none()
        if not customer:
            return

        extractor = FeatureExtractor()
        features = extractor.extract(
            {
                "session_count": int(procedural_data.get("session_count", 0)),
                "price_inquiry_count": int(procedural_data.get("price_inquiry_count", 0)),
                "active_days": int(procedural_data.get("active_days", 0)),
                "intent_keyword_count": int(procedural_data.get("intent_keyword_count", 0)),
            },
            {"budget_min": customer.budget_min, "budget_max": customer.budget_max},
        )
        model = get_lead_score_model()
        score, cluster = model.predict(features)
        customer.lead_score = float(score)
        customer.cluster = cluster

        from app.repositories.mysql.models import LeadScoreHistory

        history = LeadScoreHistory(
            customer_id=customer_id,
            score=score,
            cluster=cluster,
            features=features,
        )
        db.add(history)
        await db.commit()
    logger.info("profile_synced", customer_id=customer_id, score=score)
