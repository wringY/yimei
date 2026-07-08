"""search_tool: Agent 主动检索知识库（GraphRAG）。"""

from langchain_core.tools import tool
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@tool
async def search_tool(query: str) -> str:
    """检索医美知识库，返回相关知识片段。

    当需要查询项目详情、价格、禁忌症、术后护理等专业知识时调用。

    Args:
        query: 检索查询，如"玻尿酸副作用"或"热玛吉适合人群"
    """
    try:
        from app.services.graphrag.retriever import HybridRetriever
        from app.services.graphrag.vector_search import VectorSearchService
        from app.services.graphrag.graph_traversal import GraphTraversalService
        from app.infrastructure.clients import get_milvus_client, get_neo4j_driver

        milvus = get_milvus_client()
        neo4j = get_neo4j_driver()
        vector_svc = VectorSearchService(milvus)
        graph_svc = GraphTraversalService(neo4j)
        retriever = HybridRetriever(vector_svc, graph_svc)

        results = await retriever.retrieve(query=query, intent="consultation")
        if not results:
            return "未检索到相关知识。"

        docs = results[:5]
        formatted = "\n".join(
            f"- {d.get('content', '')}" for d in docs
        )
        logger.info("search_tool_called", query=query, result_count=len(docs))
        return f"检索到 {len(docs)} 条相关知识：\n{formatted}"
    except Exception as e:
        logger.warning("search_tool_failed", query=query, error=str(e))
        return "知识检索失败，请基于已有信息回答。"
