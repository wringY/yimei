import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="worker.tasks.crm_followup.scan_and_followup_task",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
)
def scan_and_followup_task(self):
    """扫描 pending 跟进记录，生成话术，标记执行。"""
    try:
        asyncio.run(_scan_and_followup())
    except Exception as exc:
        logger.error("crm_followup_task_failed", error=str(exc))
        raise self.retry(exc=exc)


async def _scan_and_followup():
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.crm.tracker import CrmTracker

    async with AsyncSessionLocal() as db:
        tracker = CrmTracker(db)
        pending = await tracker.get_pending(limit=50)
        logger.info("crm_scan_pending", count=len(pending))
        for record in pending:
            # 生产中：调用 LLM 生成话术，发送通知
            # 此处简化：直接标记完成
            await tracker.mark_done(record["id"])
        await db.commit()
    logger.info("crm_followup_done", processed=len(pending))
