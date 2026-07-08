"""retrieval_node — executes Hybrid GraphRAG retrieval and injects results into state."""

from app.agent.state import AgentState
from app.services.graphrag.retriever import HybridRetriever
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


async def retrieval_node(state: AgentState, retriever: HybridRetriever) -> dict:
    """执行 Hybrid GraphRAG 检索。优先使用改写后的 query，回退原始 query。"""
    try:
        # 优先用改写后的 query（关键词组合，召回更准），回退原始 query
        query = state.get("rewritten_query") or ""
        if not query:
            query = state["messages"][-1].content if state["messages"] else ""
        profile: dict = {}
        if state.get("memory_context"):
            profile = state["memory_context"].factual

        results = await retriever.retrieve(
            query=query,
            intent=state.get("intent", "consultation"),
            user_profile=profile,
        )
        logger.info(
            "retrieval_done",
            result_count=len(results),
            query_used=query[:50],
            session_id=state["session_id"],
        )
        return {"retrieval_results": results}
    except Exception as e:
        logger.warning("retrieval_node_failed", error=str(e))
        return {
            "retrieval_results": [],
            "node_errors": state.get("node_errors", []) + [str(e)],
        }
