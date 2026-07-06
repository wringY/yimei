from unittest.mock import patch, MagicMock


def test_celery_app_configured():
    from worker.celery_app import celery_app
    assert celery_app.conf.task_serializer == "json"
    assert "worker.tasks.crm_followup" in celery_app.conf.include


def test_beat_schedule_contains_required_tasks():
    from worker.celery_app import celery_app
    schedule_keys = list(celery_app.conf.beat_schedule.keys())
    assert any("crm" in k for k in schedule_keys)
    assert any("score" in k for k in schedule_keys)


def test_sync_profile_task_is_registered():
    from worker.celery_app import celery_app
    # Trigger import of all modules listed in celery_app.conf.include
    celery_app.loader.import_default_modules()
    task_names = list(celery_app.tasks.keys())
    assert "worker.tasks.profile_sync.sync_profile_task" in task_names
