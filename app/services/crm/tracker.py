from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.repositories.mysql.models import CrmFollowup
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class CrmTracker:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def create_followup(
        self,
        customer_id: int,
        action: str,
        script: str | None = None,
        scheduled_at: datetime | None = None,
    ) -> int:
        try:
            followup = CrmFollowup(
                customer_id=customer_id,
                action=action,
                script=script,
                status="pending",
                scheduled_at=scheduled_at,
            )
            self._db.add(followup)
            await self._db.flush()
            logger.info("crm_followup_created", customer_id=customer_id, action=action)
            return followup.id
        except Exception as e:
            logger.warning("crm_create_failed", error=str(e))
            return -1

    async def mark_done(self, followup_id: int) -> bool:
        try:
            result = await self._db.execute(
                select(CrmFollowup).where(CrmFollowup.id == followup_id)
            )
            followup = result.scalar_one_or_none()
            if not followup:
                return False
            followup.status = "done"
            followup.executed_at = datetime.utcnow()
            await self._db.flush()
            return True
        except Exception as e:
            logger.warning("crm_mark_done_failed", error=str(e))
            return False

    async def get_pending(self, limit: int = 50) -> list[dict]:
        try:
            result = await self._db.execute(
                select(CrmFollowup)
                .where(CrmFollowup.status == "pending")
                .order_by(CrmFollowup.scheduled_at.asc())
                .limit(limit)
            )
            records = result.scalars().all()
            return [
                {
                    "id": r.id,
                    "customer_id": r.customer_id,
                    "action": r.action,
                    "script": r.script,
                    "scheduled_at": str(r.scheduled_at) if r.scheduled_at else None,
                }
                for r in records
            ]
        except Exception as e:
            logger.warning("crm_get_pending_failed", error=str(e))
            return []
