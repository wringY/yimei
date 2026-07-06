from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.infrastructure.clients import get_redis
from app.services.profile.base_profile import BaseProfileService
from app.services.profile.inferred_profile import InferredProfileService
from app.services.profile.timeline import ProfileTimelineService
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


class CustomerCreate(BaseModel):
    name: str | None = None
    phone: str | None = None
    age: int | None = None
    gender: str | None = None
    allergy_history: str | None = None
    budget_min: float | None = None
    budget_max: float | None = None
    surgery_records: dict | None = None


class CustomerUpdate(BaseModel):
    name: str | None = None
    phone: str | None = None
    age: int | None = None
    allergy_history: str | None = None
    budget_min: float | None = None
    budget_max: float | None = None


@router.get("")
async def list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    cluster: str | None = Query(None),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    return await svc.list(page=page, page_size=page_size, cluster_filter=cluster)


@router.post("", status_code=201)
async def create_customer(
    body: CustomerCreate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    customer_id = await svc.create(body.model_dump(exclude_none=True))
    return {"id": customer_id}


@router.get("/{customer_id}")
async def get_customer(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    base_svc = BaseProfileService(db)
    redis = get_redis()
    inferred_svc = InferredProfileService(db, redis)
    timeline_svc = ProfileTimelineService(db)

    base = await base_svc.get(customer_id)
    if not base:
        raise HTTPException(status_code=404, detail="客户不存在")

    inferred = await inferred_svc.get(customer_id)
    reflection = await inferred_svc.get_reflection(customer_id)
    timeline = await timeline_svc.get(customer_id, limit=10)

    return {
        "base_profile": base,
        "inferred_profile": inferred,
        "memory_reflection": reflection,
        "profile_timeline": timeline,
    }


@router.patch("/{customer_id}")
async def update_customer(
    customer_id: int,
    body: CustomerUpdate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    success = await svc.update(customer_id, body.model_dump(exclude_none=True))
    if not success:
        raise HTTPException(status_code=404, detail="客户不存在")
    return {"status": "ok"}
