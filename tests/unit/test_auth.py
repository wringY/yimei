import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_infra():
    with (
        patch("app.main.get_redis") as mr,
        patch("app.main.get_neo4j_driver") as mn,
        patch("app.main.get_milvus_client") as mm,
        patch("app.main._ping_mysql", new=AsyncMock(return_value=True)),
    ):
        mr.return_value = AsyncMock(ping=AsyncMock(return_value=True))
        mn.return_value = AsyncMock(ping=AsyncMock(return_value=True))
        mm.return_value = MagicMock(ping=MagicMock(return_value=True), ensure_collection=MagicMock())
        yield


@pytest.mark.asyncio
async def test_login_success(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin123"})
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_login_wrong_password(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_protected_endpoint_without_token(mock_infra):
    """占位：后续受保护接口应返回 401。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/auth/login")  # GET 不存在，405
    assert resp.status_code in (404, 405)


@pytest.mark.asyncio
async def test_refresh_with_valid_token(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login_resp = await client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "admin123"}
        )
        refresh_token = login_resp.json()["refresh_token"]
        resp = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert resp.status_code == 200
    assert "access_token" in resp.json()
