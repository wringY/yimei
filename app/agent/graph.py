"""LangGraph agent workflow assembly."""

from langgraph.graph import StateGraph, END

from app.agent.state import AgentState
from app.agent.nodes.intent import intent_node
from app.agent.nodes.memory_load import memory_load_node
from app.agent.nodes.query_rewrite import query_rewrite_node
from app.agent.nodes.retrieval import retrieval_node
from app.agent.nodes.reasoning import reasoning_node
from app.agent.nodes.generate import generate_node
from app.agent.nodes.profile_update import profile_update_node
from app.services.memory.manager import MemoryManager
from app.services.graphrag.retriever import HybridRetriever
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


def build_graph(memory_manager: MemoryManager, retriever: HybridRetriever):
    """构建并编译 LangGraph Agent 工作流。

    Args:
        memory_manager: MemoryManager instance (may be None for tests)
        retriever: HybridRetriever instance

    Returns:
        CompiledGraph: compiled LangGraph workflow
    """
    graph = StateGraph(AgentState)

    # 注册节点（通过闭包注入依赖）
    # Note: node name "intent" conflicts with AgentState key "intent", so we use "detect_intent"
    graph.add_node("detect_intent", intent_node)
    graph.add_node("query_rewrite", query_rewrite_node)

    async def _memory_load(s):
        return await memory_load_node(s, memory_manager)

    async def _retrieval(s):
        return await retrieval_node(s, retriever)

    graph.add_node("memory_load", _memory_load)
    graph.add_node("retrieval", _retrieval)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("generate", generate_node)
    graph.add_node("profile_update", profile_update_node)

    # 边定义：detect_intent → query_rewrite → memory_load → retrieval → reasoning → generate → profile_update → END
    graph.set_entry_point("detect_intent")
    graph.add_edge("detect_intent", "query_rewrite")
    graph.add_edge("query_rewrite", "memory_load")
    graph.add_edge("memory_load", "retrieval")
    graph.add_edge("retrieval", "reasoning")
    graph.add_edge("reasoning", "generate")
    graph.add_edge("generate", "profile_update")
    graph.add_edge("profile_update", END)

    logger.info("graph_compiled", nodes=["detect_intent", "query_rewrite", "memory_load", "retrieval", "reasoning", "generate", "profile_update"])
    return graph.compile()
