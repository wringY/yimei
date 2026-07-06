from fastapi import APIRouter
from app.api.v1 import auth, knowledge, chat, customers

router = APIRouter()

router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(knowledge.router, prefix="/knowledge", tags=["knowledge"])
router.include_router(chat.router, prefix="/chat", tags=["chat"])
router.include_router(customers.router, prefix="/customers", tags=["customers"])
