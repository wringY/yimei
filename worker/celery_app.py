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
        "worker.tasks.script_generation",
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
    "model-retrain-weekly": {
        # 暂时复用 batch_score_task 作为占位符，后续可拆分为独立 retrain 任务
        "task": "worker.tasks.score_batch.batch_score_task",
        "schedule": crontab(hour=3, minute=0, day_of_week=0),  # 每周日凌晨 3 点
    },
    "generate-scripts-hourly": {
        "task": "worker.tasks.script_generation.generate_scripts_task",
        "schedule": crontab(minute=15),  # 每小时第 15 分钟，错开 crm_followup
        "args": (50,),
    },
}
