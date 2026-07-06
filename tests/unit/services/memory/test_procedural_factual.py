import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.memory.procedural import ProceduralMemoryService
from app.services.memory.factual import FactualMemoryService


@pytest.mark.asyncio
async def test_procedural_increment_accumulates():
    mock_redis = AsyncMock()
    mock_redis.hincrby = AsyncMock(return_value=3)
    svc = ProceduralMemoryService(mock_redis)
    count = await svc.increment(1, "price_inquiry_count")
    assert count == 3
    mock_redis.hincrby.assert_awaited_once_with("proc_mem:1", "price_inquiry_count", 1)


@pytest.mark.asyncio
async def test_procedural_get_all_returns_int_values():
    mock_redis = AsyncMock()
    mock_redis.hgetall.return_value = {"price_inquiry_count": "5", "session_count": "3"}
    svc = ProceduralMemoryService(mock_redis)
    result = await svc.get_all(1)
    assert result["price_inquiry_count"] == 5
    assert isinstance(result["session_count"], int)


@pytest.mark.asyncio
async def test_factual_get_returns_dict():
    mock_db = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.name = "李四"
    mock_customer.age = 28
    mock_customer.gender = "女"
    mock_customer.allergy_history = None
    mock_customer.budget_min = 5000.0
    mock_customer.budget_max = 20000.0
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = FactualMemoryService(mock_db)
    data = await svc.get(1)
    assert data["name"] == "李四"
    assert data["age"] == 28


@pytest.mark.asyncio
async def test_factual_update_records_diff():
    mock_db = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.name = "李四"
    mock_customer.age = 28
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()

    svc = FactualMemoryService(mock_db)
    success = await svc.update(1, {"age": 29}, trigger="user_correction")
    assert success is True
    mock_db.add.assert_called_once()  # ProfileTimeline 记录
