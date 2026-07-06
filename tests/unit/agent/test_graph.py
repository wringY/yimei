"""Tests for LangGraph agent graph assembly and end-to-end flow."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_graph_runs_end_to_end():
    """完整图跑通，所有节点被调用，最终生成回答。"""
    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[])

    with patch("app.agent.nodes.generate.get_llm") as mock_llm_fn:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = MagicMock(content="玻尿酸效果持续约1年。")
        mock_llm_fn.return_value = mock_llm

        from app.agent.graph import build_graph
        from app.agent.state import make_initial_state

        graph = build_graph(None, mock_retriever)
        state = make_initial_state("sess1", "user1", "玻尿酸效果如何")
        result = await graph.ainvoke(state)

    assert len(result["generated_tokens"]) > 0
    assert result["intent"] in ("consultation", "recommendation", "booking", "complaint", "complex")


@pytest.mark.asyncio
async def test_graph_intent_flows_correctly():
    """推荐意图正确识别并传递到最终 state。"""
    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[])

    with patch("app.agent.nodes.generate.get_llm") as mock_llm_fn:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = MagicMock(content="好的，为您推荐以下项目。")
        mock_llm_fn.return_value = mock_llm

        from app.agent.graph import build_graph
        from app.agent.state import make_initial_state

        graph = build_graph(None, mock_retriever)
        state = make_initial_state("sess2", "user1", "推荐一个适合我的项目")
        result = await graph.ainvoke(state)

    assert result["intent"] == "recommendation"
