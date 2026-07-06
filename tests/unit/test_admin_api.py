import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_dashboard_requires_admin_role(mock_all_infra):
    """consultant 角色访问 /api/admin/dashboard 应返回 403。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "consultant", "password": "consult123"},
        )
        token = login.json()["access_token"]
        resp = await client.get(
            "/api/admin/dashboard",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_dashboard_accessible_by_admin(mock_all_infra):
    """admin 角色访问 /api/admin/dashboard 不应返回 401/403。"""
    mock_scalar = MagicMock()
    mock_scalar.scalar_one.return_value = 10
    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(return_value=mock_scalar)
    mock_db.commit = AsyncMock()
    mock_db.rollback = AsyncMock()

    async def _fake_session():
        yield mock_db

    with patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_local:
        mock_ctx = MagicMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_session_local.return_value = mock_ctx

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "admin123"},
            )
            token = login.json()["access_token"]
            resp = await client.get(
                "/api/admin/dashboard",
                headers={"Authorization": f"Bearer {token}"},
            )
    # 不应是 401/403；DB mock 可能不完整导致 500，但权限检查已通过
    assert resp.status_code != 401
    assert resp.status_code != 403


@pytest.mark.asyncio
async def test_memory_endpoint_requires_auth(mock_all_infra):
    """未携带 token 访问 /api/admin/memory/1 应返回 401。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/admin/memory/1")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_customers_endpoint_requires_admin_role(mock_all_infra):
    """consultant 角色访问 /api/admin/customers 应返回 403。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "consultant", "password": "consult123"},
        )
        token = login.json()["access_token"]
        resp = await client.get(
            "/api/admin/customers",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_memory_delete_requires_admin_role(mock_all_infra):
    """consultant 角色 DELETE /api/admin/memory/1 应返回 403。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "consultant", "password": "consult123"},
        )
        token = login.json()["access_token"]
        resp = await client.delete(
            "/api/admin/memory/1",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 403
