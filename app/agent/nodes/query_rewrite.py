"""query_rewrite_node — rewrites user query for better retrieval.

口语化问题（"玻尿酸打完能喝酒吗"）改写为检索友好的关键词组合
（"玻尿酸 注射 术后 注意事项 饮酒 禁忌"），提升 BM25 + 向量召回率。

使用小模型（get_small_llm）控制成本；改写失败时回退原始 query。
"""

from app.agent.state import AgentState
from app.infrastructure.llm import get_small_llm
from app.infrastructure.llm_tracker import tracked_ainvoke
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

REWRITE_PROMPT = """你是医美知识检索的查询改写助手。把用户的口语化问题改写为检索友好的关键词组合。

要求：
1. 提取核心实体（项目名、部位、效果、禁忌、价格等）
2. 补充隐含的医美术语（如"打完"→"术后"、"喝酒"→"饮酒禁忌"）
3. 用空格分隔关键词，不要整句
4. 保留用户关心的核心意图

示例：
- "玻尿酸打完能喝酒吗" → "玻尿酸 注射 术后 注意事项 饮酒 禁忌"
- "热玛吉做完脸会肿吗" → "热玛吉 射频 术后 反应 红肿 副作用"
- "瘦脸针多少钱" → "瘦脸针 肉毒素 咬肌 价格 费用"

用户问题：{query}
改写结果（只输出关键词，不要解释）："""


async def query_rewrite_node(state: AgentState) -> dict:
    """将用户原始 query 改写为检索友好的关键词组合，存入 state['rewritten_query']。"""
    try:
        last_query = state["messages"][-1].content if state["messages"] else ""
        if not last_query.strip():
            return {"rewritten_query": last_query}

        small_llm = get_small_llm()
        prompt = REWRITE_PROMPT.format(query=last_query)
        response = await tracked_ainvoke(
            small_llm, prompt,
            node_name="query_rewrite",
            session_id=state.get("session_id"),
            customer_id=state.get("customer_id"),
            level="l1",
        )
        rewritten = (response.content or "").strip()
        # 简单校验：改写结果不应过长（关键词组合通常 < 50 字符）且非空
        if rewritten and len(rewritten) < 100 and "\n" not in rewritten:
            logger.info(
                "query_rewritten",
                original=last_query[:50],
                rewritten=rewritten[:50],
                session_id=state["session_id"],
            )
            return {"rewritten_query": rewritten}

        # 改写结果异常，回退原始 query
        logger.info("query_rewrite_fallback", reason="invalid_output", original=last_query[:50])
        return {"rewritten_query": last_query}
    except Exception as e:
        logger.warning("query_rewrite_failed", error=str(e))
        # 失败降级：用原始 query
        last_query = state["messages"][-1].content if state.get("messages") else ""
        return {
            "rewritten_query": last_query,
            "node_errors": state.get("node_errors", []) + [str(e)],
        }
