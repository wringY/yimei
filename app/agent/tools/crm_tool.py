"""crm_tool: 创建 CRM 跟进记录。"""

from langchain_core.tools import tool
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@tool
async def crm_tool(customer_id: int, action: str, note: str = "", scenario: str = "post_consultation") -> str:
    """为客户创建一条 CRM 跟进记录，并自动生成个性化跟进话术。

    当识别到客户有明确意向（如询问价格、预约、比较项目）时调用，
    以便销售团队及时跟进。话术由 LLM 基于客户画像和近期洞察生成。

    Args:
        customer_id: 客户 ID
        action: 跟进动作，如"电话回访""发送项目资料""预约到院"
        note: 跟进备注（客户的具体需求或顾虑），会作为话术生成的补充上下文
        scenario: 跟进场景，影响话术风格。可选值：
            immediate_call / recommend_entry_project / content_nurture /
            reactivation_campaign / post_consultation / price_inquiry
    """
    try:
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.services.crm.tracker import CrmTracker
        from app.services.crm.script_generator import generate_followup_script
        from datetime import datetime, timedelta

        # 1. AI 生成个性化话术（基于画像 + reflection）
        script = await generate_followup_script(
            customer_id=customer_id,
            scenario=scenario,
        )
        # 若有备注，拼接到话术
        if note:
            script = f"{script}\n\n【顾问备注】{note}"

        # 2. 创建跟进记录
        async with AsyncSessionLocal() as db:
            tracker = CrmTracker(db)
            scheduled_at = datetime.utcnow() + timedelta(hours=2)  # 默认 2 小时后跟进
            followup_id = await tracker.create_followup(
                customer_id=customer_id,
                action=action,
                script=script,
                scheduled_at=scheduled_at,
            )
            await db.commit()

        if followup_id == -1:
            return "跟进记录创建失败。"

        logger.info(
            "crm_tool_called",
            customer_id=customer_id,
            action=action,
            followup_id=followup_id,
            script_generated=True,
        )
        return (
            f"已创建跟进记录（ID: {followup_id}），动作: {action}，计划 2 小时后执行。\n"
            f"已生成个性化话术：\n{script}"
        )
    except Exception as e:
        logger.warning("crm_tool_failed", customer_id=customer_id, error=str(e))
        return "跟进记录创建失败。"
