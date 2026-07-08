"""Unit tests for AI script generator and enhanced crm_tool."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_generate_followup_script_uses_customer_profile():
    mock_customer = MagicMock()
    mock_customer.id = 1
    mock_customer.name = "张三"
    mock_customer.age = 30
    mock_customer.budget_min = 5000.0
    mock_customer.budget_max = 20000.0
    mock_customer.lead_score = 75.0

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    mock_response = MagicMock()
    mock_response.content = "张三您好，考虑到您对微创项目的兴趣，为您推荐水光针入门套餐..."

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.profile.inferred_profile.InferredProfileService") as mock_inf_cls,
        patch("app.infrastructure.clients.get_redis"),
        patch("app.services.crm.script_generator.get_llm") as mock_llm_fn,
        patch("app.services.crm.script_generator.tracked_ainvoke", new_callable=AsyncMock) as mock_tracked,
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_inf = AsyncMock()
        mock_inf.get.return_value = {
            "decision_style": "rational",
            "price_sensitivity": 0.7,
            "risk_sensitivity": 0.5,
            "interest_categories": ["皮肤"],
            "trust_pattern": "evidence_first",
        }
        mock_inf.get_reflection.return_value = None
        mock_inf_cls.return_value = mock_inf
        mock_tracked.return_value = mock_response
        mock_llm_fn.return_value = MagicMock()

        from app.services.crm.script_generator import generate_followup_script

        script = await generate_followup_script(customer_id=1, scenario="post_consultation")

    assert "张三" in script or "您好" in script
    mock_tracked.assert_called_once()


@pytest.mark.asyncio
async def test_generate_followup_script_fallback_on_error():
    """LLM 失败时返回兜底话术，不抛异常。"""
    mock_customer = MagicMock()
    mock_customer.id = 1
    mock_customer.name = "李四"
    mock_customer.age = None
    mock_customer.budget_min = None
    mock_customer.budget_max = None
    mock_customer.lead_score = 0.0

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.profile.inferred_profile.InferredProfileService") as mock_inf_cls,
        patch("app.infrastructure.clients.get_redis"),
        patch("app.services.crm.script_generator.get_llm"),
        patch("app.services.crm.script_generator.tracked_ainvoke", new_callable=AsyncMock) as mock_tracked,
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_inf = AsyncMock()
        mock_inf.get.return_value = {}
        mock_inf.get_reflection.return_value = None
        mock_inf_cls.return_value = mock_inf
        mock_tracked.side_effect = Exception("LLM down")

        from app.services.crm.script_generator import generate_followup_script

        script = await generate_followup_script(customer_id=1)

    assert "医美顾问" in script  # 兜底话术


@pytest.mark.asyncio
async def test_generate_followup_script_customer_not_found():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.profile.inferred_profile.InferredProfileService"),
        patch("app.infrastructure.clients.get_redis"),
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

        from app.services.crm.script_generator import generate_followup_script

        script = await generate_followup_script(customer_id=999)

    assert "医美顾问" in script  # 兜底


@pytest.mark.asyncio
async def test_crm_tool_generates_script_and_creates_followup():
    """验证增强后的 crm_tool 同时生成话术和创建记录。直接 mock script_generator。"""
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()
    mock_db.commit = AsyncMock()

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.crm.tracker.CrmTracker") as mock_tracker_cls,
        patch("app.services.crm.script_generator.generate_followup_script", new_callable=AsyncMock) as mock_gen,
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

        mock_tracker = AsyncMock()
        mock_tracker.create_followup.return_value = 99
        mock_tracker_cls.return_value = mock_tracker

        mock_gen.return_value = "王五您好，为您推荐热玛吉项目..."

        from app.agent.tools.crm_tool import crm_tool

        result = await crm_tool.ainvoke({
            "customer_id": 1,
            "action": "电话回访",
            "note": "客户询问热玛吉价格",
            "scenario": "price_inquiry",
        })

    assert "99" in result
    assert "王五" in result
    mock_gen.assert_called_once_with(customer_id=1, scenario="price_inquiry")
