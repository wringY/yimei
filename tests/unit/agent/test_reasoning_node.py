# tests/unit/agent/test_reasoning_node.py
import pytest
from unittest.mock import AsyncMock, patch
from app.agent.nodes.reasoning import reasoning_node, _is_key_action
from app.agent.state import make_initial_state


def test_is_key_action_detects_price_inquiry():
    assert _is_key_action("这个多少钱") is True
    assert _is_key_action("你好") is False


@pytest.mark.asyncio
async def test_reasoning_node_l1_for_simple_message():
    state = make_initial_state("s", "u", "你好，想了解一下")
    result = await reasoning_node(state)
    assert result["reflection_level"] == 1
    assert result["reflection_output"]["level"] == "L1"


@pytest.mark.asyncio
async def test_reasoning_node_l2_for_price_inquiry():
    state = make_initial_state("s", "u", "玻尿酸多少钱？")
    state["lead_score"] = 0.0  # 不满足 L3 门控

    mock_response = AsyncMock()
    mock_response.content = '{"barriers": ["价格敏感"]}'

    mock_llm = AsyncMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    with (
        patch("app.agent.nodes.reasoning.get_small_llm", return_value=mock_llm),
        patch("app.agent.nodes.reasoning._l3_gate_pass", new_callable=AsyncMock, return_value=False),
    ):
        result = await reasoning_node(state)
        assert result["reflection_level"] == 2


@pytest.mark.asyncio
async def test_reasoning_node_degrades_on_error():
    state = make_initial_state("s", "u", "纠结中")

    with patch("app.agent.nodes.reasoning._is_key_action", side_effect=Exception("err")):
        result = await reasoning_node(state)
    assert result["reflection_level"] == 1
    assert "L1_fallback" in result["reflection_output"]["level"]
