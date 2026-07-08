from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.repositories.mysql.models import Customer, ProfileTimeline
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

FACTUAL_FIELDS = {"name", "age", "gender", "allergy_history", "budget_min", "budget_max"}


class FactualMemoryService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def get(self, customer_id: int) -> dict:
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            customer = result.scalar_one_or_none()
            if not customer:
                return {}
            return {
                "name": customer.name,
                "age": customer.age,
                "gender": customer.gender,
                "allergy_history": customer.allergy_history,
                "budget_min": customer.budget_min,
                "budget_max": customer.budget_max,
                "lead_score": float(customer.lead_score or 0.0),
                "cluster": customer.cluster.value if customer.cluster else None,
            }
        except Exception as e:
            logger.warning("factual_get_failed", error=str(e))
            return {}

    async def update(
        self, customer_id: int, updates: dict, trigger: str = "conversation"
    ) -> bool:
        """带冲突检测：记录变更历史（ProfileTimeline append-only），保留最新值。"""
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            customer = result.scalar_one_or_none()
            if not customer:
                return False

            diff = {}
            for field, new_val in updates.items():
                if field not in FACTUAL_FIELDS:
                    continue
                old_val = getattr(customer, field, None)
                if old_val != new_val:
                    diff[field] = {"old": old_val, "new": new_val}
                    setattr(customer, field, new_val)

            if diff:
                timeline = ProfileTimeline(
                    customer_id=customer_id, diff=diff, trigger=trigger
                )
                self._db.add(timeline)
                logger.info(
                    "factual_updated",
                    customer_id=customer_id,
                    fields=list(diff.keys()),
                )
            return True
        except Exception as e:
            logger.warning("factual_update_failed", error=str(e))
            return False
