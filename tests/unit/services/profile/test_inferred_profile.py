# tests/unit/services/profile/test_inferred_profile.py
import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from app.services.profile.inferred_profile import InferredProfileService, DEFAULT_INFERRED_PROFILE


@pytest.mark.asyncio
async def test_get_returns_default_when_no_profile():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.inferred_profile = None
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = InferredProfileService(mock_db, mock_redis)
    result = await svc.get(1)
    assert result["decision_style"] == "unknown"
    assert "price_sensitivity" in result


@pytest.mark.asyncio
async def test_update_records_diff_in_timeline():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.inferred_profile = {"decision_style": "unknown", "risk_sensitivity": 0.5,
                                       "price_sensitivity": 0.5, "interest_categories": [],
                                       "trust_pattern": "unknown"}
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()

    svc = InferredProfileService(mock_db, mock_redis)
    success = await svc.update(1, {"decision_style": "rational"}, trigger="l3_reasoning")
    assert success is True
    mock_db.add.assert_called_once()  # ProfileTimeline 记录


@pytest.mark.asyncio
async def test_save_and_get_reflection():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    stored = {}

    async def mock_set(key, value, ttl=None):
        stored[key] = value

    async def mock_get(key):
        return stored.get(key)

    mock_redis.set = mock_set
    mock_redis.get = mock_get

    svc = InferredProfileService(mock_db, mock_redis)
    await svc.save_reflection(1, {"barriers": ["价格敏感"], "interest_shift": "抗衰"})
    result = await svc.get_reflection(1)
    assert result["barriers"] == ["价格敏感"]
    assert result["interest_shift"] == "抗衰"
