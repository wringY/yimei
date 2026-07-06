import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.profile.timeline import ProfileTimelineService


@pytest.mark.asyncio
async def test_get_returns_formatted_records():
    mock_db = AsyncMock()
    from datetime import datetime
    mock_record = MagicMock()
    mock_record.id = 1
    mock_record.diff = {"decision_style": {"old": "unknown", "new": "rational"}}
    mock_record.trigger = "l3_reasoning"
    mock_record.created_at = datetime.utcnow()

    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [mock_record]
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = ProfileTimelineService(mock_db)
    records = await svc.get(customer_id=1)
    assert len(records) == 1
    assert records[0]["trigger"] == "l3_reasoning"
    assert "old" in records[0]["diff"]["decision_style"]


@pytest.mark.asyncio
async def test_add_creates_new_record():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.flush = AsyncMock()

    svc = ProfileTimelineService(mock_db)
    success = await svc.add(
        customer_id=1,
        diff={"risk_sensitivity": {"old": 0.5, "new": 0.8}},
        trigger="l3_reasoning"
    )
    assert success is True
    mock_db.add.assert_called_once()
