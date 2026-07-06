import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_list_customers_requires_auth(mock_all_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/customers")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_get_customer_404_when_not_found(mock_all_infra):
    with (
        patch("app.api.v1.customers.BaseProfileService") as mock_base_cls,
        patch("app.api.v1.customers.InferredProfileService"),
        patch("app.api.v1.customers.ProfileTimelineService"),
        patch("app.api.v1.customers.get_redis"),
    ):
        mock_base = AsyncMock()
        mock_base.get.return_value = None
        mock_base_cls.return_value = mock_base

        from app.main import app
        # 先登录拿 token
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post("/api/v1/auth/login",
                                      json={"username": "admin", "password": "admin123"})
            token = login.json()["access_token"]
            resp = await client.get(
                "/api/v1/customers/9999",
                headers={"Authorization": f"Bearer {token}"}
            )
    assert resp.status_code == 404
