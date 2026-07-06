"""Unit tests for generate_node and profile_update_node."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.agent.nodes.generate import generate_node, _build_context_str
from app.agent.state import make_initial_state
from app.services.memory.manager import MemoryContext


@pytest.mark.asyncio
async def test_generate_node_returns_ai_message():
    state = make_initial_state("s", "u", "玻尿酸效果如何？")
    with patch("app.agent.nodes.generate.get_llm") as mock_llm_fn:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = MagicMock(content="玻尿酸效果通常持续6-12个月。")
        mock_llm_fn.return_value = mock_llm
        result = await generate_node(state)
    assert len(result["generated_tokens"]) == 1
    assert "玻尿酸" in result["generated_tokens"][0]


@pytest.mark.asyncio
async def test_generate_node_fallback_on_llm_error():
    state = make_initial_state("s", "u", "任意")
    with patch("app.agent.nodes.generate.get_llm") as mock_llm_fn:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = Exception("LLM timeout")
        mock_llm_fn.return_value = mock_llm
        result = await generate_node(state)
    assert "暂时无法回答" in result["generated_tokens"][0]
    assert len(result["node_errors"]) > 0


def test_build_context_str_includes_retrieval():
    state = make_initial_state("s", "u", "test")
    state["retrieval_results"] = [{"content": "玻尿酸价格约3000元", "rerank_score": 0.9}]
    ctx_str = _build_context_str(state)
    assert "玻尿酸价格" in ctx_str


def test_build_context_str_empty_when_no_context():
    state = make_initial_state("s", "u", "test")
    ctx_str = _build_context_str(state)
    assert ctx_str == ""
