"""Unit tests for retrieval_node and memory_load_node."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.agent.nodes.retrieval import retrieval_node
from app.agent.nodes.memory_load import memory_load_node
from app.agent.state import make_initial_state
from app.services.memory.manager import MemoryContext


# ---------------------------------------------------------------------------
# retrieval_node tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retrieval_node_returns_results():
    state = make_initial_state("s", "u", "玻尿酸多少钱")
    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[
        {"content": "玻尿酸价格约3000-8000元", "rerank_score": 0.9}
    ])
    result = await retrieval_node(state, mock_retriever)
    assert len(result["retrieval_results"]) == 1


@pytest.mark.asyncio
async def test_retrieval_node_degrades_on_error():
    state = make_initial_state("s", "u", "玻尿酸")
    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(side_effect=Exception("Error"))
    result = await retrieval_node(state, mock_retriever)
    assert result["retrieval_results"] == []
    assert len(result["node_errors"]) > 0


@pytest.mark.asyncio
async def test_retrieval_node_passes_intent_and_profile():
    """retrieval_node should forward intent and factual profile to retriever."""
    state = make_initial_state("s", "u", "热玛吉", customer_id=42)
    ctx = MemoryContext(factual={"name": "张三", "age": 30})
    state["memory_context"] = ctx
    state["intent"] = "recommendation"

    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[{"content": "热玛吉适合30+人群"}])

    result = await retrieval_node(state, mock_retriever)

    mock_retriever.retrieve.assert_awaited_once_with(
        query="热玛吉",
        intent="recommendation",
        user_profile={"name": "张三", "age": 30},
    )
    assert result["retrieval_results"] == [{"content": "热玛吉适合30+人群"}]


@pytest.mark.asyncio
async def test_retrieval_node_empty_messages():
    """retrieval_node should handle empty messages list without crashing."""
    state = make_initial_state("s", "u", "")
    state["messages"] = []
    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[])
    result = await retrieval_node(state, mock_retriever)
    assert result["retrieval_results"] == []


# ---------------------------------------------------------------------------
# memory_load_node tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_load_node_returns_context():
    """memory_load_node should return a populated MemoryContext."""
    state = make_initial_state("s", "u", "想做热玛吉", customer_id=99)
    expected_ctx = MemoryContext(
        episodic=[{"content": "上次咨询热玛吉"}],
        semantic=[{"content": "偏好无创项目"}],
        procedural={"query_count": 5},
        factual={"name": "李四"},
    )
    mock_manager = MagicMock()
    mock_manager.load = AsyncMock(return_value=expected_ctx)

    result = await memory_load_node(state, mock_manager)

    assert result["memory_context"] is expected_ctx
    mock_manager.load.assert_awaited_once_with(
        customer_id=99,
        session_id="s",
        query="想做热玛吉",
    )


@pytest.mark.asyncio
async def test_memory_load_node_zero_customer_id_returns_empty():
    """customer_id == 0 should return empty MemoryContext without calling manager."""
    state = make_initial_state("s", "u", "玻尿酸", customer_id=0)
    mock_manager = MagicMock()
    mock_manager.load = AsyncMock()

    result = await memory_load_node(state, mock_manager)

    assert isinstance(result["memory_context"], MemoryContext)
    assert result["memory_context"].episodic == []
    mock_manager.load.assert_not_awaited()


@pytest.mark.asyncio
async def test_memory_load_node_none_customer_id_returns_empty():
    """customer_id == None should return empty MemoryContext (treats as anonymous)."""
    state = make_initial_state("s", "u", "玻尿酸", customer_id=None)
    mock_manager = MagicMock()
    mock_manager.load = AsyncMock()

    result = await memory_load_node(state, mock_manager)

    assert isinstance(result["memory_context"], MemoryContext)
    mock_manager.load.assert_not_awaited()


@pytest.mark.asyncio
async def test_memory_load_node_degrades_on_error():
    """On exception, memory_load_node should return empty MemoryContext and append node_errors."""
    state = make_initial_state("s", "u", "热玛吉", customer_id=5)
    mock_manager = MagicMock()
    mock_manager.load = AsyncMock(side_effect=RuntimeError("DB timeout"))

    result = await memory_load_node(state, mock_manager)

    assert isinstance(result["memory_context"], MemoryContext)
    assert result["memory_context"].episodic == []
    assert "DB timeout" in result["node_errors"][0]
