from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import Customer, Conversation, CrmFollowup

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("")
async def get_dashboard(
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    # 总客户数
    total_customers = (await db.execute(
        select(func.count()).select_from(Customer).where(Customer.is_active == True)
    )).scalar_one()

    # 今日会话数（近 24h）
    yesterday = datetime.utcnow() - timedelta(hours=24)
    today_conversations = (await db.execute(
        select(func.count()).select_from(Conversation).where(Conversation.created_at >= yesterday)
    )).scalar_one()

    # Lead Score 分布
    score_dist = {}
    for label, min_s, max_s in [("0-30", 0, 30), ("31-60", 31, 60), ("61-80", 61, 80), ("81-100", 81, 100)]:
        count = (await db.execute(
            select(func.count()).select_from(Customer).where(
                Customer.lead_score >= min_s,
                Customer.lead_score <= max_s,
                Customer.is_active == True,
            )
        )).scalar_one()
        score_dist[label] = count

    # 待处理跟进数
    pending_followups = (await db.execute(
        select(func.count()).select_from(CrmFollowup).where(CrmFollowup.status == "pending")
    )).scalar_one()

    # 高意向客户数（score >= 70）
    high_intent_count = (await db.execute(
        select(func.count()).select_from(Customer).where(
            Customer.lead_score >= 70,
            Customer.is_active == True,
        )
    )).scalar_one()

    return {
        "total_customers": total_customers,
        "today_conversations": today_conversations,
        "lead_score_distribution": score_dist,
        "pending_followups": pending_followups,
        "high_intent_customers": high_intent_count,
    }
