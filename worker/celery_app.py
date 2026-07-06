from celery import Celery
from celery.schedules import crontab
from app.config import settings

celery_app = Celery(
    "yimei",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "worker.tasks.crm_followup",
        "worker.tasks.profile_sync",
        "worker.tasks.score_batch",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

celery_app.conf.beat_schedule = {
    "scan-crm-followups-hourly": {
        "task": "worker.tasks.crm_followup.scan_and_followup_task",
        "schedule": crontab(minute=0),  # 每小时整点
    },
    "batch-score-daily": {
        "task": "worker.tasks.score_batch.batch_score_task",
        "schedule": crontab(hour=2, minute=0),  # 每天凌晨 2 点
    },
}
