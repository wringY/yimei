from datetime import datetime, timedelta
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete
from app.repositories.mysql.models import EpisodicMemory
from app.services.memory.manager import IMPORTANCE_THRESHOLD, EPISODIC_TTL_DAYS
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class EpisodicMemoryService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def save(
        self, customer_id: int, session_id: str,
        content: str, importance: float = 0.5
    ) -> bool:
        if importance < IMPORTANCE_THRESHOLD:
            logger.debug("episodic_skipped_low_importance", customer_id=customer_id, importance=importance)
            return False
        try:
            expires_at = datetime.utcnow() + timedelta(days=EPISODIC_TTL_DAYS)
            mem = EpisodicMemory(
                customer_id=customer_id, session_id=session_id,
                content=content, importance=importance, expires_at=expires_at,
            )
            self._db.add(mem)
            await self._db.flush()
            logger.info("episodic_saved", customer_id=customer_id, importance=importance)
            return True
        except Exception as e:
            logger.warning("episodic_save_failed", error=str(e))
            return False

    async def load_recent(self, customer_id: int, limit: int = 10) -> list[dict]:
        try:
            now = datetime.utcnow()
            result = await self._db.execute(
                select(EpisodicMemory)
                .where(
                    EpisodicMemory.customer_id == customer_id,
                    EpisodicMemory.expires_at > now,
                )
                .order_by(EpisodicMemory.created_at.desc())
                .limit(limit)
            )
            memories = result.scalars().all()
            return [
                {
                    "id": m.id, "content": m.content,
                    "importance": m.importance, "created_at": str(m.created_at),
                }
                for m in memories
            ]
        except Exception as e:
            logger.warning("episodic_load_failed", error=str(e))
            return []

    async def count(self, customer_id: int) -> int:
        try:
            now = datetime.utcnow()
            result = await self._db.execute(
                select(func.count()).where(
                    EpisodicMemory.customer_id == customer_id,
                    EpisodicMemory.expires_at > now,
                )
            )
            return result.scalar_one()
        except Exception:
            return 0

    async def expire_old(self) -> int:
        try:
            now = datetime.utcnow()
            result = await self._db.execute(
                delete(EpisodicMemory).where(EpisodicMemory.expires_at < now)
            )
            return result.rowcount
        except Exception as e:
            logger.warning("episodic_expire_failed", error=str(e))
            return 0
