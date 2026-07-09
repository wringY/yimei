"""End-to-end agent integration test.

验证完整 Agent 工作流：用户消息 → 7 节点执行 → 流式回答生成。
需要真实 LLM API + 真实基础设施。
"""

import pytest

from tests.integration import pytestmark  # noqa: F401  应用跳过标记


@pytest.mark.asyncio
async def test_agent_full_workflow_consultation():
    """测试完整咨询流程：简单问候应返回非空回答。"""
    from app.agent.state import make_initial_state
    from app.agent.nodes.intent import intent_node
    from app.agent.nodes.query_rewrite import query_rewrite_node
    from app.agent.nodes.memory_load import memory_load_node
    from app.agent.nodes.retrieval import retrieval_node
    from app.agent.nodes.reasoning import reasoning_node
    from app.agent.nodes.generate import generate_node
    from app.services.memory.manager import build_memory_manager
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.graphrag.vector_search import VectorSearchService
    from app.services.graphrag.graph_traversal import GraphTraversalService
    from app.services.graphrag.retriever import HybridRetriever
    from app.infrastructure.clients import get_milvus_client, get_neo4j_driver

    state = make_initial_state(
        session_id="integration-test-1",
        user_id="test_user",
        user_message="玻尿酸注射有什么效果？价格多少？",
        customer_id=None,
    )

    # 执行 7 节点工作流
    state.update(await intent_node(state))
    assert state["intent"] in ("consultation", "recommendation", "complex")

    state.update(await query_rewrite_node(state))
    assert state["rewritten_query"]  # 改写后非空

    async with AsyncSessionLocal() as db:
        memory_manager = await build_memory_manager(db)
        state.update(await memory_load_node(state, memory_manager))

    # 无 customer_id 时记忆为空，lead_score=0
    assert state["lead_score"] == 0.0

    milvus = get_milvus_client()
    neo4j = get_neo4j_driver()
    retriever = HybridRetriever(VectorSearchService(milvus), GraphTraversalService(neo4j))
    state.update(await retrieval_node(state, retriever))

    state.update(await reasoning_node(state))
    assert state["reflection_level"] in (1, 2, 3)

    state.update(await generate_node(state))
    assert state["generated_tokens"]
    assert len(state["generated_tokens"][0]) > 0
    # 回答应包含医美相关内容
    assert any(kw in state["generated_tokens"][0] for kw in ["玻尿酸", "注射", "价格", "效果"])


@pytest.mark.asyncio
async def test_agent_health_check_integration():
    """集成测试：健康检查应返回所有服务状态。"""
    from app.infrastructure.clients import get_redis, get_neo4j_driver, get_milvus_client

    redis = get_redis()
    neo4j = get_neo4j_driver()
    milvus = get_milvus_client()

    assert await redis.ping() is True
    assert await neo4j.ping() is True
    assert milvus.ping() is True
