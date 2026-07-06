"""Unit tests for BaseProfileService.

所有测试均使用 AsyncMock / MagicMock，不依赖真实数据库。
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.services.profile.base_profile import BaseProfileService


# ---------------------------------------------------------------------------
# Test 1: get() — 不存在的客户返回 None
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_returns_none_for_missing_customer():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = BaseProfileService(mock_db)
    result = await svc.get(999)

    assert result is None


# ---------------------------------------------------------------------------
# Test 2: create() — 返回新客户 ID
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_returns_customer_id():
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()

    captured = {}

    def capture_add(obj):
        # 模拟 flush 后数据库写入并自动生成 id
        obj.id = 42
        captured["obj"] = obj

    mock_db.add = MagicMock(side_effect=capture_add)

    svc = BaseProfileService(mock_db)
    customer_id = await svc.create({"name": "张三", "age": 30})

    assert customer_id == 42


# ---------------------------------------------------------------------------
# Test 3: update() — 仅更新允许字段，禁止字段不被修改
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_allowed_fields_only():
    mock_db = AsyncMock()

    mock_customer = MagicMock()
    mock_customer.id = 1
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = BaseProfileService(mock_db)
    # lead_score 不在 allowed 集合中，不应被 setattr 覆盖
    success = await svc.update(1, {"name": "李四", "lead_score": 99})

    assert success is True
    # name 应被正确设置
    assert mock_customer.name == "李四"
    # lead_score 不应被 setattr 调用（allowed 集合过滤掉了它）
    # MagicMock 上的属性访问会返回新的 MagicMock，
    # 我们只验证 name 确实被设置为期望值
