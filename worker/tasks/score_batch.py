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
    from app.repositories.mysql.models import Customer, LeadScoreHistory
    from app.services.lead_score.model import get_lead_score_model
    from app.services.lead_score.trainer import FeatureExtractor
    from app.repositories.redis.client import RedisClient
    from sqlalchemy import select

    model = get_lead_score_model()
    extractor = FeatureExtractor()
    redis = RedisClient()

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Customer).where(Customer.is_active == True))
        customers = result.scalars().all()
        updated = 0
        for c in customers:
            try:
                procedural_data = await redis.hgetall(f"proc_mem:{c.id}")
                # hgetall 返回 dict[str, str]，需要转 int
                proc_int = {k: int(v) for k, v in procedural_data.items()}
                features = extractor.extract(
                    proc_int,
                    {"budget_min": c.budget_min, "budget_max": c.budget_max},
                )
                score, cluster = model.predict(features)
                c.lead_score = float(score)
                c.cluster = cluster
                history = LeadScoreHistory(
                    customer_id=c.id, score=score, cluster=cluster, features=features
                )
                db.add(history)
                updated += 1
            except Exception as e:
                import structlog
                structlog.get_logger(__name__).warning(
                    "batch_score_customer_failed", customer_id=c.id, error=str(e)
                )
        await db.commit()
    logger.info("batch_score_done", updated=updated)
    # NOTE: 如果将来添加模型再训练逻辑，调用方需在训练完成后调用
    # trainer.save_model_version_async(version, xgb_path, kmeans_path) 写入 ModelVersion 记录。
