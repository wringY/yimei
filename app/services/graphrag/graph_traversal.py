import asyncio
from app.repositories.neo4j.client import Neo4jClient
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

NEO4J_TIMEOUT = 5  # 秒


class GraphTraversalService:
    def __init__(self, neo4j: Neo4jClient):
        self._neo4j = neo4j

    async def query_project_info(self, project_name: str) -> list[dict]:
        """查询项目的效果、禁忌症、替代方案（2跳）。"""
        cypher = """
        MATCH (p:Project {name: $name})
        OPTIONAL MATCH (p)-[:HAS_EFFECT]->(e:Effect)
        OPTIONAL MATCH (p)-[:CONTRAINDICATED_BY]->(c:Condition)
        OPTIONAL MATCH (p)-[:ALTERNATIVE_TO]->(a:Project)
        RETURN
            p.name AS project,
            collect(DISTINCT e.name) AS effects,
            collect(DISTINCT c.name) AS contraindications,
            collect(DISTINCT a.name) AS alternatives
        LIMIT 10
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"name": project_name}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="query_project_info", project=project_name)
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []

    async def find_suitable_projects(self, age_range: str, skin_type: str) -> list[dict]:
        """根据用户特征查找适合的项目。"""
        cypher = """
        MATCH (p:Project)-[:SUITABLE_FOR]->(u:UserProfile)
        WHERE u.age_range = $age_range OR u.skin_type = $skin_type
        RETURN p.name AS project, p.category AS category,
               p.price_min AS price_min, p.price_max AS price_max
        LIMIT 20
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"age_range": age_range, "skin_type": skin_type}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="find_suitable_projects")
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []

    async def multi_hop_search(self, entity: str, max_hops: int = 2) -> list[dict]:
        """从实体出发做 N 跳通用遍历，返回路径节点。"""
        cypher = f"""
        MATCH path = (start {{name: $entity}})-[*1..{max_hops}]-(end)
        RETURN [node in nodes(path) | node.name] AS path_nodes,
               [rel in relationships(path) | type(rel)] AS rel_types
        LIMIT 50
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"entity": entity}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="multi_hop_search", entity=entity)
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []
