"""Unit tests for admin funnel/analytics API."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_funnel_requires_admin_role(mock_all_infra):
    """consultant 角色应被拒绝（403）。"""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "consultant", "password": "consult123"},
        )
        token = login.json()["access_token"]
        resp = await client.get(
            "/api/admin/analytics/funnel",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_funnel_requires_auth(mock_all_infra):
    """无 token 应返回 401。"""
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/admin/analytics/funnel")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_project_popularity_requires_auth(mock_all_infra):
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/admin/analytics/project-popularity")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_crm_stats_requires_auth(mock_all_infra):
    from app.main import app
    from httpx import AsyncClient, ASGITransport

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/admin/analytics/crm-stats")
    assert resp.status_code == 401
