"""Unit tests for query_rewrite_node."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.agent.nodes.query_rewrite import query_rewrite_node
from app.agent.state import make_initial_state


@pytest.mark.asyncio
async def test_query_rewrite_produces_keywords():
    state = make_initial_state("s", "u", "玻尿酸打完能喝酒吗")

    mock_response = MagicMock()
    mock_response.content = "玻尿酸 注射 术后 注意事项 饮酒 禁忌"

    with (
        patch("app.agent.nodes.query_rewrite.get_small_llm") as mock_llm_fn,
        patch("app.agent.nodes.query_rewrite.tracked_ainvoke", new_callable=AsyncMock) as mock_tracked,
    ):
        mock_tracked.return_value = mock_response
        mock_llm_fn.return_value = MagicMock()

        result = await query_rewrite_node(state)

    assert "rewritten_query" in result
    assert "玻尿酸" in result["rewritten_query"]
    assert "饮酒" in result["rewritten_query"]


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_on_empty_message():
    state = make_initial_state("s", "u", "")
    state["messages"] = []

    with patch("app.agent.nodes.query_rewrite.get_small_llm"):
        result = await query_rewrite_node(state)

    # 空消息应直接返回空字符串，不调用 LLM
    assert result["rewritten_query"] == ""


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_when_output_too_long():
    state = make_initial_state("s", "u", "玻尿酸")

    # 改写结果过长（> 100 字符），应回退原始 query
    mock_response = MagicMock()
    mock_response.content = "这是一段非常长的改写结果" * 20

    with (
        patch("app.agent.nodes.query_rewrite.get_small_llm"),
        patch("app.agent.nodes.query_rewrite.tracked_ainvoke", new_callable=AsyncMock) as mock_tracked,
    ):
        mock_tracked.return_value = mock_response
        result = await query_rewrite_node(state)

    assert result["rewritten_query"] == "玻尿酸"


@pytest.mark.asyncio
async def test_query_rewrite_falls_back_on_exception():
    state = make_initial_state("s", "u", "热玛吉多少钱")

    with (
        patch("app.agent.nodes.query_rewrite.get_small_llm"),
        patch("app.agent.nodes.query_rewrite.tracked_ainvoke", new_callable=AsyncMock) as mock_tracked,
    ):
        mock_tracked.side_effect = Exception("LLM timeout")
        result = await query_rewrite_node(state)

    # 异常时回退原始 query
    assert result["rewritten_query"] == "热玛吉多少钱"
    assert len(result.get("node_errors", [])) > 0


@pytest.mark.asyncio
async def test_retrieval_node_uses_rewritten_query():
    """验证 retrieval_node 优先使用 rewritten_query。"""
    from app.agent.nodes.retrieval import retrieval_node

    state = make_initial_state("s", "u", "玻尿酸打完能喝酒吗")
    state["rewritten_query"] = "玻尿酸 注射 术后 饮酒 禁忌"

    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[])

    await retrieval_node(state, mock_retriever)

    # 验证 retriever 收到的是改写后的 query
    call_args = mock_retriever.retrieve.call_args
    assert call_args[1]["query"] == "玻尿酸 注射 术后 饮酒 禁忌"


@pytest.mark.asyncio
async def test_retrieval_node_falls_back_to_original_query():
    """rewritten_query 为空时回退原始 query。"""
    from app.agent.nodes.retrieval import retrieval_node

    state = make_initial_state("s", "u", "原始问题")
    state["rewritten_query"] = ""

    mock_retriever = MagicMock()
    mock_retriever.retrieve = AsyncMock(return_value=[])

    await retrieval_node(state, mock_retriever)

    call_args = mock_retriever.retrieve.call_args
    assert call_args[1]["query"] == "原始问题"
