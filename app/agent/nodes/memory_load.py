"""memory_load_node — loads four memory types and injects MemoryContext into state."""

from app.agent.state import AgentState
from app.services.memory.manager import MemoryManager, MemoryContext
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


async def memory_load_node(state: AgentState, memory_manager: MemoryManager) -> dict:
    """加载四类记忆，聚合为 MemoryContext 注入 state。

    同时从事实记忆中提取 lead_score 注入 state，激活 L3 推理门控。
    """
    try:
        customer_id = state.get("customer_id") or 0
        if customer_id == 0:
            return {"memory_context": MemoryContext()}

        last_query = state["messages"][-1].content if state["messages"] else ""
        ctx = await memory_manager.load(
            customer_id=customer_id,
            session_id=state["session_id"],
            query=last_query,
        )
        # 从事实记忆提取 lead_score，激活 reasoning_node 的 L3 门控
        lead_score = float(ctx.factual.get("lead_score", 0.0)) if ctx.factual else 0.0
        logger.info(
            "memory_loaded",
            customer_id=customer_id,
            episodic_count=len(ctx.episodic),
            semantic_count=len(ctx.semantic),
            lead_score=lead_score,
        )
        return {
            "memory_context": ctx,
            "lead_score": lead_score,
        }
    except Exception as e:
        logger.warning("memory_load_node_failed", error=str(e))
        return {
            "memory_context": MemoryContext(),
            "node_errors": state.get("node_errors", []) + [str(e)],
        }
