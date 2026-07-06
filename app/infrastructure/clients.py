from functools import lru_cache
from app.repositories.redis.client import RedisClient
from app.repositories.neo4j.client import Neo4jClient
from app.repositories.milvus.client import MilvusClient


@lru_cache(maxsize=1)
def get_redis() -> RedisClient:
    return RedisClient()


@lru_cache(maxsize=1)
def get_neo4j_driver() -> Neo4jClient:
    return Neo4jClient()


@lru_cache(maxsize=1)
def get_milvus_client() -> MilvusClient:
    return MilvusClient()
