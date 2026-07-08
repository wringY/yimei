from fastapi import APIRouter
from app.api.admin import dashboard, customers, memory, funnel

router = APIRouter()
router.include_router(dashboard.router, prefix="/dashboard", tags=["admin"])
router.include_router(customers.router, prefix="/customers", tags=["admin"])
router.include_router(memory.router, prefix="/memory", tags=["admin"])
router.include_router(funnel.router, prefix="/analytics", tags=["admin"])
