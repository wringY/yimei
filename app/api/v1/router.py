from fastapi import APIRouter
from app.api.v1 import auth, knowledge, chat

router = APIRouter()

router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(knowledge.router, prefix="/knowledge", tags=["knowledge"])
router.include_router(chat.router, prefix="/chat", tags=["chat"])
