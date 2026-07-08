"""recommend_tool: 根据客户画像推荐医美项目。"""

from langchain_core.tools import tool
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@tool
async def recommend_tool(customer_id: int, need: str) -> str:
    """根据客户画像和需求推荐合适的医美项目。

    当客户询问"推荐项目""适合我""哪个好"时调用。

    Args:
        customer_id: 客户 ID
        need: 客户需求描述，如"抗衰"或"改善皱纹"
    """
    try:
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.services.profile.inferred_profile import InferredProfileService
        from app.infrastructure.clients import get_redis
        from sqlalchemy import select
        from app.repositories.mysql.models import Customer

        async with AsyncSessionLocal() as db:
            redis = get_redis()
            inferred_svc = InferredProfileService(db, redis)

            result = await db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            customer = result.scalar_one_or_none()
            if not customer:
                return "客户不存在，无法推荐。"

            profile = await inferred_svc.get(customer_id)
            budget_min = customer.budget_min or 0
            budget_max = customer.budget_max or 0

        # 基于画像的简单推荐规则
        interest = profile.get("interest_categories", [])
        risk_sens = profile.get("risk_sensitivity", 0.5)
        price_sens = profile.get("price_sensitivity", 0.5)

        recommendations = []
        if "抗衰" in interest or need in ("抗衰", "紧致", "提升"):
            if budget_max >= 15000:
                recommendations.append("热玛吉（射频紧肤，效果持续1-2年，15000-30000元）")
            else:
                recommendations.append("超声刀（HIFU提升，8000-20000元）")
        if "塑形" in interest or "瘦脸" in need:
            recommendations.append("瘦脸针（肉毒素注射，2000-5000元）")
        if "皮肤" in interest or need in ("补水", "提亮", "毛孔"):
            if price_sens > 0.6:
                recommendations.append("光子嫩肤（性价比高，1500-3000元/次）")
            else:
                recommendations.append("水光针（深层补水，1500-4000元/次）")
        if "除皱" in need:
            recommendations.append("肉毒素除皱（眉间纹/鱼尾纹，1500-5000元）")

        if not recommendations:
            recommendations.append("水光针（基础保养，适合初次体验）")

        if risk_sens > 0.7:
            risk_note = "（注：客户风险敏感度高，优先推荐无创/微创项目）"
        else:
            risk_note = ""

        logger.info(
            "recommend_tool_called",
            customer_id=customer_id,
            need=need,
            count=len(recommendations),
        )
        return f"基于客户画像推荐：\n" + "\n".join(f"- {r}" for r in recommendations) + risk_note
    except Exception as e:
        logger.warning("recommend_tool_failed", customer_id=customer_id, error=str(e))
        return "推荐服务暂时不可用。"
