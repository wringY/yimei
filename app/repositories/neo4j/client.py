from neo4j import AsyncGraphDatabase, AsyncDriver
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class Neo4jClient:
    def __init__(self):
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            max_connection_pool_size=20,
        )

    async def run_query(self, cypher: str, params: dict | None = None) -> list[dict]:
        try:
            async with self._driver.session() as session:
                result = await session.run(cypher, params or {})
                records = await result.data()
                return records
        except Exception as e:
            logger.warning("neo4j_query_failed", cypher=cypher[:100], error=str(e))
            return []

    async def ping(self) -> bool:
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception as e:
            logger.warning("neo4j_ping_failed", error=str(e))
            return False

    async def close(self) -> None:
        try:
            await self._driver.close()
        except Exception as e:
            logger.warning("neo4j_close_failed", error=str(e))
