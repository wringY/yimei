"""AI script generator: LLM-based personalized follow-up script.

基于客户画像 + Memory Reflection + 历史对话，生成个性化跟进话术。
供 crm_tool 和 Celery generate_script_task 调用。
"""

from app.infrastructure.llm import get_llm
from app.infrastructure.llm_tracker import tracked_ainvoke
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

SCRIPT_PROMPT_TEMPLATE = """你是一位资深的医美客户顾问，擅长撰写温暖、专业、不推销的跟进话术。

请根据以下客户信息，生成一段个性化的微信跟进话术（150字以内）：

【客户基本信息】
姓名：{name}
年龄段：{age}
预算范围：{budget}

【客户画像（推断）】
决策风格：{decision_style}
价格敏感度：{price_sensitivity}
风险敏感度：{risk_sensitivity}
兴趣方向：{interest_categories}
信任模式：{trust_pattern}

【近期认知洞察（Memory Reflection）】
{reflection}

【跟进场景】
{scenario}

【当前 Lead Score】{lead_score}/100

要求：
1. 语气温暖、像朋友关心，避免生硬推销
2. 针对客户的决策风格调整话术（冲动型→制造紧迫感；理性型→提供数据）
3. 如有 reflection 中的障碍，主动化解（如价格敏感→提分期/入门项目）
4. 结尾给出明确的下一步行动（如"周三下午方便通话吗"）
5. 150字以内

直接输出话术，不要加引号或解释："""

SCENARIOS = {
    "immediate_call": "高意向高价值客户，需立即电话跟进，话术用于微信预热",
    "recommend_entry_project": "高意向但预算有限，推荐分期方案或入门级项目",
    "content_nurture": "低意向但活跃，发送有价值的内容培育信任",
    "reactivation_campaign": "长期沉默客户，唤醒式问候",
    "post_consultation": "客户刚完成在线咨询，跟进答疑解惑",
    "price_inquiry": "客户多次询价，针对性价格沟通",
}


async def generate_followup_script(
    customer_id: int,
    scenario: str = "post_consultation",
    session_id: str | None = None,
) -> str:
    """生成个性化跟进话术。

    Args:
        customer_id: 客户 ID
        scenario: 跟进场景（见 SCENARIOS）
        session_id: 关联会话 ID（用于追踪）

    Returns:
        生成的跟进话术字符串（失败时返回通用兜底话术）
    """
    try:
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.services.profile.inferred_profile import InferredProfileService
        from app.infrastructure.clients import get_redis
        from sqlalchemy import select
        from app.repositories.mysql.models import Customer
        import json

        async with AsyncSessionLocal() as db:
            redis = get_redis()
            inferred_svc = InferredProfileService(db, redis)

            result = await db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            customer = result.scalar_one_or_none()
            if not customer:
                return "您好，我是您的医美顾问，近期有任何疑问随时联系我。"

            profile = await inferred_svc.get(customer_id)
            reflection_raw = await inferred_svc.get_reflection(customer_id)
            reflection_str = "暂无近期洞察"
            if reflection_raw:
                try:
                    reflection_data = json.loads(reflection_raw) if isinstance(reflection_raw, str) else reflection_raw
                    reflection_str = reflection_data.get("raw", str(reflection_data))[:200]
                except Exception:
                    reflection_str = str(reflection_raw)[:200]

        budget_str = "未知"
        if customer.budget_min and customer.budget_max:
            budget_str = f"{int(customer.budget_min)}-{int(customer.budget_max)}元"

        prompt = SCRIPT_PROMPT_TEMPLATE.format(
            name=customer.name or "客户",
            age=customer.age or "未知",
            budget=budget_str,
            decision_style=profile.get("decision_style", "unknown"),
            price_sensitivity=profile.get("price_sensitivity", 0.5),
            risk_sensitivity=profile.get("risk_sensitivity", 0.5),
            interest_categories=profile.get("interest_categories", []),
            trust_pattern=profile.get("trust_pattern", "unknown"),
            reflection=reflection_str,
            scenario=SCENARIOS.get(scenario, scenario),
            lead_score=int(customer.lead_score or 0),
        )

        llm = get_llm()
        response = await tracked_ainvoke(
            llm, prompt,
            node_name="script_generation",
            session_id=session_id,
            customer_id=customer_id,
            level="default",
        )
        script = (response.content or "").strip()
        # 去除可能的引号包裹
        if script and script[0] in "\"'" and script[-1] in "\"'":
            script = script[1:-1]

        logger.info(
            "script_generated",
            customer_id=customer_id,
            scenario=scenario,
            length=len(script),
        )
        return script or "您好，我是您的医美顾问，近期有任何疑问随时联系我。"
    except Exception as e:
        logger.warning("script_generation_failed", customer_id=customer_id, error=str(e))
        return "您好，我是您的医美顾问，近期有任何疑问随时联系我。"
