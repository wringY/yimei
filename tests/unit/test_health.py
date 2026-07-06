import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport


@pytest.mark.asyncio
async def test_health_returns_ok_when_all_services_up():
    with (
        patch("app.main.get_redis") as mock_redis_fn,
        patch("app.main.get_neo4j_driver") as mock_neo4j_fn,
        patch("app.main.get_milvus_client") as mock_milvus_fn,
        patch("app.main._ping_mysql", new=AsyncMock(return_value=True)),
    ):
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis_fn.return_value = mock_redis

        mock_neo4j = AsyncMock()
        mock_neo4j.ping.return_value = True
        mock_neo4j_fn.return_value = mock_neo4j

        mock_milvus = MagicMock()
        mock_milvus.ping.return_value = True
        mock_milvus.ensure_collection = MagicMock()
        mock_milvus_fn.return_value = mock_milvus

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["services"]["redis"] == "ok"
        assert data["services"]["mysql"] == "ok"


@pytest.mark.asyncio
async def test_health_returns_degraded_when_neo4j_down():
    with (
        patch("app.main.get_redis") as mock_redis_fn,
        patch("app.main.get_neo4j_driver") as mock_neo4j_fn,
        patch("app.main.get_milvus_client") as mock_milvus_fn,
        patch("app.main._ping_mysql", new=AsyncMock(return_value=True)),
    ):
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis_fn.return_value = mock_redis

        mock_neo4j = AsyncMock()
        mock_neo4j.ping.return_value = False
        mock_neo4j_fn.return_value = mock_neo4j

        mock_milvus = MagicMock()
        mock_milvus.ping.return_value = True
        mock_milvus.ensure_collection = MagicMock()
        mock_milvus_fn.return_value = mock_milvus

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["services"]["neo4j"] == "error"


@pytest.mark.asyncio
async def test_health_returns_degraded_when_mysql_down():
    with (
        patch("app.main.get_redis") as mock_redis_fn,
        patch("app.main.get_neo4j_driver") as mock_neo4j_fn,
        patch("app.main.get_milvus_client") as mock_milvus_fn,
        patch("app.main._ping_mysql", new=AsyncMock(return_value=False)),
    ):
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis_fn.return_value = mock_redis

        mock_neo4j = AsyncMock()
        mock_neo4j.ping.return_value = True
        mock_neo4j_fn.return_value = mock_neo4j

        mock_milvus = MagicMock()
        mock_milvus.ping.return_value = True
        mock_milvus.ensure_collection = MagicMock()
        mock_milvus_fn.return_value = mock_milvus

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["services"]["mysql"] == "error"
