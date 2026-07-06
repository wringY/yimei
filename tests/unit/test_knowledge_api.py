# tests/unit/test_knowledge_api.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_all(mock_all_infra):
    """复用 conftest mock_all_infra，额外 mock DB 和业务依赖。"""
    return mock_all_infra


@pytest.mark.asyncio
async def test_create_knowledge_doc_requires_auth(mock_all):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/knowledge", json={
            "title": "玻尿酸", "content": "内容", "category": "注射"
        })
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_list_knowledge_docs_requires_auth(mock_all):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/knowledge")
    assert resp.status_code == 401
