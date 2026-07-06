import redis.asyncio as aioredis
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class RedisClient:
    def __init__(self):
        self._pool = aioredis.ConnectionPool.from_url(
            settings.redis_url, max_connections=20, decode_responses=True
        )
        self._client = aioredis.Redis(connection_pool=self._pool)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        try:
            if ttl:
                await self._client.setex(key, ttl, value)
            else:
                await self._client.set(key, value)
        except Exception as e:
            logger.warning("redis_set_failed", key=key, error=str(e))

    async def get(self, key: str) -> str | None:
        try:
            return await self._client.get(key)
        except Exception as e:
            logger.warning("redis_get_failed", key=key, error=str(e))
            return None

    async def delete(self, key: str) -> None:
        try:
            await self._client.delete(key)
        except Exception as e:
            logger.warning("redis_delete_failed", key=key, error=str(e))

    async def incr(self, key: str, ttl: int | None = None) -> int:
        """原子递增，返回新值。异常时返回 -1（表示 Redis 故障，调用方应按 fail-closed 处理）。"""
        try:
            count = await self._client.incr(key)
            if ttl and count == 1:
                await self._client.expire(key, ttl)
            return count
        except Exception as e:
            logger.warning("redis_incr_failed", key=key, error=str(e))
            return -1  # Sentinel: Redis 故障，调用方应 fail-closed

    async def hset(self, key: str, mapping: dict) -> None:
        try:
            await self._client.hset(key, mapping=mapping)
        except Exception as e:
            logger.warning("redis_hset_failed", key=key, error=str(e))

    async def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        """原子递增 Hash 中指定字段的值。"""
        try:
            return await self._client.hincrby(key, field, amount)
        except Exception as e:
            logger.warning("redis_hincrby_failed", key=key, field=field, error=str(e))
            return 0

    async def hgetall(self, key: str) -> dict:
        try:
            return await self._client.hgetall(key)
        except Exception as e:
            logger.warning("redis_hgetall_failed", key=key, error=str(e))
            return {}

    async def ping(self) -> bool:
        try:
            return await self._client.ping()
        except Exception as e:
            logger.warning("redis_ping_failed", error=str(e))
            return False

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except Exception as e:
            logger.warning("redis_close_failed", error=str(e))
