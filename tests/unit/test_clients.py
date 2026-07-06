"""Unit tests for Redis, Neo4j, and Milvus client wrappers.

All external dependencies are mocked — no real connections are required.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_redis_set_get():
    with patch("app.repositories.redis.client.aioredis.Redis") as mock_redis_cls:
        mock_r = AsyncMock()
        mock_redis_cls.return_value = mock_r
        mock_r.get.return_value = "hello"

        from app.repositories.redis.client import RedisClient
        client = RedisClient.__new__(RedisClient)
        client._client = mock_r
        await client.set("k", "v")
        val = await client.get("k")
        assert val == "hello"


@pytest.mark.asyncio
async def test_redis_incr_sets_ttl_on_first():
    with patch("app.repositories.redis.client.aioredis.Redis") as mock_redis_cls:
        mock_r = AsyncMock()
        mock_redis_cls.return_value = mock_r
        mock_r.incr.return_value = 1

        from app.repositories.redis.client import RedisClient
        client = RedisClient.__new__(RedisClient)
        client._client = mock_r
        count = await client.incr("counter", ttl=86400)
        assert count == 1
        mock_r.expire.assert_called_once_with("counter", 86400)


def test_milvus_search_formats_result():
    from app.repositories.milvus.client import MilvusClient
    client = MilvusClient.__new__(MilvusClient)
    mock_inner = MagicMock()
    client._client = mock_inner
    mock_inner.search.return_value = [[
        {"id": 1, "distance": 0.9, "entity": {"content": "玻尿酸", "doc_id": 10}}
    ]]
    results = client.search("knowledge_chunks", [0.1] * 1536, top_k=5)
    assert results[0]["id"] == 1
    assert results[0]["content"] == "玻尿酸"
    assert results[0]["distance"] == 0.9
