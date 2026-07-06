import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime
from app.services.crm.tracker import CrmTracker
from app.services.crm.scheduler import FollowupScheduler


@pytest.mark.asyncio
async def test_create_followup_returns_id():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.flush = AsyncMock()

    def capture(obj):
        obj.id = 10
    mock_db.add.side_effect = capture

    svc = CrmTracker(mock_db)
    followup_id = await svc.create_followup(1, "immediate_call", "您好，请问方便通话吗？")
    assert followup_id == 10


@pytest.mark.asyncio
async def test_mark_done_returns_false_for_missing():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = CrmTracker(mock_db)
    result = await svc.mark_done(9999)
    assert result is False


def test_scheduler_decides_immediate_call_for_high_value():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(80, "high_intent_high_value")
    assert result["action"] == "immediate_call"
    assert result["urgency"] == "high"


def test_scheduler_decides_reactivation_for_churn_risk():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(20, "silent_churn_risk")
    assert result["action"] == "reactivation_campaign"


def test_scheduler_returns_default_for_unknown_cluster():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(50, "unknown_cluster")
    assert "action" in result
