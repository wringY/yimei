"""Unit tests for agent tools."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_search_tool_returns_formatted_results():
    with (
        patch("app.services.graphrag.retriever.HybridRetriever") as mock_ret_cls,
        patch("app.services.graphrag.vector_search.VectorSearchService"),
        patch("app.services.graphrag.graph_traversal.GraphTraversalService"),
        patch("app.infrastructure.clients.get_milvus_client"),
        patch("app.infrastructure.clients.get_neo4j_driver"),
    ):
        mock_ret = MagicMock()
        mock_ret.retrieve = AsyncMock(return_value=[
            {"content": "玻尿酸注射可改善面部凹陷", "rerank_score": 0.9}
        ])
        mock_ret_cls.return_value = mock_ret

        from app.agent.tools.search_tool import search_tool

        result = await search_tool.ainvoke({"query": "玻尿酸"})
        assert "玻尿酸" in result
        assert "检索到" in result


@pytest.mark.asyncio
async def test_recommend_tool_returns_recommendations():
    mock_customer = MagicMock()
    mock_customer.budget_min = 5000
    mock_customer.budget_max = 30000

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.profile.inferred_profile.InferredProfileService") as mock_inf_cls,
        patch("app.infrastructure.clients.get_redis"),
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_inf = AsyncMock()
        mock_inf.get.return_value = {
            "interest_categories": ["抗衰"],
            "risk_sensitivity": 0.5,
            "price_sensitivity": 0.5,
        }
        mock_inf_cls.return_value = mock_inf

        from app.agent.tools.recommend_tool import recommend_tool

        result = await recommend_tool.ainvoke({"customer_id": 1, "need": "抗衰"})
        assert "热玛吉" in result


@pytest.mark.asyncio
async def test_score_tool_returns_score_and_cluster():
    mock_customer = MagicMock()
    mock_customer.lead_score = 75.0
    mock_customer.cluster = MagicMock()
    mock_customer.cluster.value = "high_intent_high_value"

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

        from app.agent.tools.score_tool import score_tool

        result = await score_tool.ainvoke({"customer_id": 1})
        assert "75" in result
        assert "高意向高价值" in result


@pytest.mark.asyncio
async def test_crm_tool_creates_followup():
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()
    mock_db.commit = AsyncMock()

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.crm.tracker.CrmTracker") as mock_tracker_cls,
    ):
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_tracker = AsyncMock()
        mock_tracker.create_followup.return_value = 42
        mock_tracker_cls.return_value = mock_tracker

        from app.agent.tools.crm_tool import crm_tool

        result = await crm_tool.ainvoke({
            "customer_id": 1,
            "action": "电话回访",
            "note": "客户询问玻尿酸价格",
        })
        assert "42" in result
        assert "电话回访" in result


def test_all_tools_registered():
    from app.agent.tools import ALL_TOOLS

    assert len(ALL_TOOLS) == 4
    tool_names = [t.name for t in ALL_TOOLS]
    assert "search_tool" in tool_names
    assert "recommend_tool" in tool_names
    assert "score_tool" in tool_names
    assert "crm_tool" in tool_names


def test_merge_tool_calls_parses_args():
    from app.agent.nodes.generate import _merge_tool_calls

    chunks = [
        {"name": "search_tool", "args": '{"query": "玻', "id": "call_1", "index": 0},
        {"name": None, "args": '尿酸"}', "id": None, "index": 0},
    ]
    result = _merge_tool_calls(chunks)
    assert len(result) == 1
    assert result[0]["name"] == "search_tool"
    assert result[0]["args"] == {"query": "玻尿酸"}
