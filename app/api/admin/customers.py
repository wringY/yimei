from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import Customer

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("")
async def admin_list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    cluster: str | None = Query(None),
    min_score: float | None = Query(None),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    query = select(Customer).where(Customer.is_active == True)
    if cluster:
        query = query.where(Customer.cluster == cluster)
    if min_score is not None:
        query = query.where(Customer.lead_score >= min_score)
    query = (
        query.order_by(Customer.lead_score.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    result = await db.execute(query)
    customers = result.scalars().all()
    return [
        {
            "id": c.id,
            "name": c.name,
            "phone": c.phone,
            "lead_score": c.lead_score,
            "cluster": c.cluster,
            "lifecycle_stage": c.lifecycle_stage,
            "inferred_profile": c.inferred_profile,
        }
        for c in customers
    ]
