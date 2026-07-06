from app.repositories.redis.client import RedisClient
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

PROCEDURAL_PREFIX = "proc_mem"


class ProceduralMemoryService:
    def __init__(self, redis: RedisClient):
        self._redis = redis

    def _key(self, customer_id: int) -> str:
        return f"{PROCEDURAL_PREFIX}:{customer_id}"

    async def increment(self, customer_id: int, key: str, amount: int = 1) -> int:
        try:
            result = await self._redis.hincrby(self._key(customer_id), key, amount)
            return result
        except Exception as e:
            logger.warning("procedural_increment_failed", error=str(e))
            return 0

    async def get_all(self, customer_id: int) -> dict:
        try:
            raw = await self._redis.hgetall(self._key(customer_id))
            return {k: int(v) for k, v in raw.items()}
        except Exception as e:
            logger.warning("procedural_get_failed", error=str(e))
            return {}
