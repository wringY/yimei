# tests/unit/services/memory/test_episodic.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.memory.episodic import EpisodicMemoryService


@pytest.mark.asyncio
async def test_save_rejects_low_importance():
    mock_db = AsyncMock()
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.1)
    assert result is False
    mock_db.add.assert_not_called()


@pytest.mark.asyncio
async def test_save_accepts_high_importance():
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.8)
    assert result is True
    mock_db.add.assert_called_once()


@pytest.mark.asyncio
async def test_save_fails_gracefully_on_db_error():
    mock_db = AsyncMock()
    mock_db.flush.side_effect = Exception("DB error")
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.9)
    assert result is False


@pytest.mark.asyncio
async def test_load_recent_returns_formatted_list():
    mock_db = AsyncMock()
    from unittest.mock import MagicMock
    from datetime import datetime, timedelta

    mock_mem = MagicMock()
    mock_mem.id = 1
    mock_mem.content = "询问玻尿酸价格"
    mock_mem.importance = 0.8
    mock_mem.created_at = datetime.utcnow()

    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [mock_mem]
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = EpisodicMemoryService(mock_db)
    result = await svc.load_recent(customer_id=1, limit=10)
    assert len(result) == 1
    assert result[0]["content"] == "询问玻尿酸价格"
    assert "importance" in result[0]
