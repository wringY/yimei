"""score_tool: 实时查询客户 Lead Score 和分群。"""

from langchain_core.tools import tool
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

CLUSTER_LABELS = {
    "high_intent_high_value": "高意向高价值（建议立即人工跟进）",
    "high_intent_low_budget": "高意向低预算（建议推荐分期/入门项目）",
    "low_intent_high_potential": "低意向高潜力（建议内容培育）",
    "silent_churn_risk": "沉默流失风险（建议唤醒活动）",
}


@tool
async def score_tool(customer_id: int) -> str:
    """查询客户当前的 Lead Score 和分群，用于判断跟进优先级。

    Args:
        customer_id: 客户 ID
    """
    try:
        from app.repositories.mysql.base import AsyncSessionLocal
        from sqlalchemy import select
        from app.repositories.mysql.models import Customer

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            customer = result.scalar_one_or_none()
            if not customer:
                return "客户不存在。"

            score = float(customer.lead_score or 0.0)
            cluster = customer.cluster.value if customer.cluster else "未分群"

        cluster_label = CLUSTER_LABELS.get(cluster, cluster)
        priority = "高" if score >= 70 else ("中" if score >= 40 else "低")

        logger.info("score_tool_called", customer_id=customer_id, score=score)
        return (
            f"客户 Lead Score: {int(score)}/100（优先级: {priority}）\n"
            f"分群: {cluster_label}"
        )
    except Exception as e:
        logger.warning("score_tool_failed", customer_id=customer_id, error=str(e))
        return "评分查询失败。"
