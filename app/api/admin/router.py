from fastapi import APIRouter
from app.api.admin import dashboard, customers, memory

router = APIRouter()
router.include_router(dashboard.router, prefix="/dashboard", tags=["admin"])
router.include_router(customers.router, prefix="/customers", tags=["admin"])
router.include_router(memory.router, prefix="/memory", tags=["admin"])
