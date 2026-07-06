from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.repositories.mysql.models import ProfileTimeline
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class ProfileTimelineService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def get(self, customer_id: int, limit: int = 20) -> list[dict]:
        try:
            result = await self._db.execute(
                select(ProfileTimeline)
                .where(ProfileTimeline.customer_id == customer_id)
                .order_by(ProfileTimeline.created_at.desc())
                .limit(limit)
            )
            records = result.scalars().all()
            return [
                {
                    "id": r.id,
                    "diff": r.diff,
                    "trigger": r.trigger,
                    "created_at": str(r.created_at),
                }
                for r in records
            ]
        except Exception as e:
            logger.warning("timeline_get_failed", error=str(e))
            return []

    async def add(self, customer_id: int, diff: dict, trigger: str) -> bool:
        """Append-only：只允许插入，不允许修改。"""
        try:
            record = ProfileTimeline(customer_id=customer_id, diff=diff, trigger=trigger)
            self._db.add(record)
            await self._db.flush()
            return True
        except Exception as e:
            logger.warning("timeline_add_failed", error=str(e))
            return False
