"""Unit tests for memory_load_node."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.agent.nodes.memory_load import memory_load_node
from app.agent.state import make_initial_state
from app.services.memory.manager import MemoryContext


@pytest.mark.asyncio
async def test_memory_load_no_customer_id_returns_empty_context():
    """customer_id 为 0 或 None 时返回空 MemoryContext。"""
    state = make_initial_state("s", "u", "你好")
    state["customer_id"] = None

    mock_manager = AsyncMock()
    result = await memory_load_node(state, mock_manager)

    assert isinstance(result["memory_context"], MemoryContext)
    assert result["memory_context"].episodic == []
    # manager.load 不应被调用
    mock_manager.load.assert_not_called()


@pytest.mark.asyncio
async def test_memory_load_loads_lead_score_into_state():
    """应从 factual 记忆提取 lead_score 注入 state，激活 L3 门控。"""
    state = make_initial_state("s", "u", "玻尿酸")
    state["customer_id"] = 42

    mock_manager = AsyncMock()
    mock_manager.load = AsyncMock(return_value=MemoryContext(
        factual={"name": "张三", "lead_score": 85.0, "cluster": "high_intent_high_value"}
    ))

    result = await memory_load_node(state, mock_manager)

    assert result["lead_score"] == 85.0
    assert result["memory_context"].factual["name"] == "张三"
    mock_manager.load.assert_called_once_with(customer_id=42, session_id="s", query="玻尿酸")


@pytest.mark.asyncio
async def test_memory_load_defaults_lead_score_to_zero():
    """factual 中无 lead_score 时默认 0.0。"""
    state = make_initial_state("s", "u", "你好")
    state["customer_id"] = 1

    mock_manager = AsyncMock()
    mock_manager.load = AsyncMock(return_value=MemoryContext(factual={"name": "李四"}))

    result = await memory_load_node(state, mock_manager)
    assert result["lead_score"] == 0.0


@pytest.mark.asyncio
async def test_memory_load_degrades_on_manager_failure():
    """manager.load 抛异常时降级返回空 MemoryContext，不中断。"""
    state = make_initial_state("s", "u", "测试")
    state["customer_id"] = 1

    mock_manager = AsyncMock()
    mock_manager.load = AsyncMock(side_effect=Exception("DB down"))

    result = await memory_load_node(state, mock_manager)

    assert isinstance(result["memory_context"], MemoryContext)
    assert result["memory_context"].episodic == []
    assert len(result["node_errors"]) > 0
