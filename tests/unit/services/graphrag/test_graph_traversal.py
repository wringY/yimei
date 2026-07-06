import pytest
from unittest.mock import AsyncMock
from app.services.graphrag.graph_traversal import GraphTraversalService


@pytest.mark.asyncio
async def test_query_project_info_returns_structured_result():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.return_value = [
        {
            "project": "玻尿酸",
            "effects": ["改善凹陷", "丰唇"],
            "contraindications": ["孕妇禁用"],
            "alternatives": ["自体脂肪"],
        }
    ]
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.query_project_info("玻尿酸")
    assert result[0]["project"] == "玻尿酸"
    assert "改善凹陷" in result[0]["effects"]


@pytest.mark.asyncio
async def test_query_project_info_returns_empty_on_timeout(monkeypatch):
    import asyncio
    mock_neo4j = AsyncMock()

    async def slow_query(*args, **kwargs):
        await asyncio.sleep(10)
        return []

    mock_neo4j.run_query = slow_query
    svc = GraphTraversalService(mock_neo4j)

    monkeypatch.setattr("app.services.graphrag.graph_traversal.NEO4J_TIMEOUT", 0.01)
    result = await svc.query_project_info("玻尿酸")
    assert result == []


@pytest.mark.asyncio
async def test_find_suitable_projects_returns_list():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.return_value = [
        {"project": "热玛吉", "category": "仪器", "price_min": 8000, "price_max": 20000}
    ]
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.find_suitable_projects("25-35", "油皮")
    assert result[0]["project"] == "热玛吉"


@pytest.mark.asyncio
async def test_neo4j_error_returns_empty():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.side_effect = Exception("Connection refused")
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.query_project_info("任意")
    assert result == []
