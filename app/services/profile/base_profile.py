"""BaseProfileService — 用户画像基础 CRUD 服务。

职责：
- 读取 / 创建 / 更新 customers 表记录
- 分页列举客户，支持 cluster 过滤
- 所有操作不向上抛异常（降级返回 None / False / []）
"""

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.repositories.mysql.models import Customer
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class BaseProfileService:
    def __init__(self, db: AsyncSession):
        self._db = db

    # ------------------------------------------------------------------
    # 读取单条画像
    # ------------------------------------------------------------------

    async def get(self, customer_id: int) -> dict | None:
        try:
            result = await self._db.execute(
                select(Customer).where(
                    Customer.id == customer_id,
                    Customer.is_active == True,  # noqa: E712
                )
            )
            c = result.scalar_one_or_none()
            if not c:
                return None
            return self._to_dict(c)
        except Exception as e:
            logger.warning("base_profile_get_failed", error=str(e))
            return None

    # ------------------------------------------------------------------
    # 创建客户记录，返回新 ID
    # ------------------------------------------------------------------

    async def create(self, data: dict) -> int:
        c = Customer(
            name=data.get("name"),
            phone=data.get("phone"),
            age=data.get("age"),
            gender=data.get("gender"),
            allergy_history=data.get("allergy_history"),
            budget_min=data.get("budget_min"),
            budget_max=data.get("budget_max"),
            surgery_records=data.get("surgery_records"),
        )
        self._db.add(c)
        await self._db.flush()
        logger.info("customer_created", customer_id=c.id)
        return c.id

    # ------------------------------------------------------------------
    # 更新允许字段
    # ------------------------------------------------------------------

    async def update(self, customer_id: int, data: dict) -> bool:
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id, Customer.is_active == True)  # noqa: E712
            )
            c = result.scalar_one_or_none()
            if not c:
                return False
            allowed = {
                "name",
                "phone",
                "age",
                "gender",
                "allergy_history",
                "budget_min",
                "budget_max",
            }
            for k, v in data.items():
                if k in allowed:
                    setattr(c, k, v)
            logger.info("customer_updated", customer_id=customer_id)
            return True
        except Exception as e:
            logger.warning("base_profile_update_failed", error=str(e))
            return False

    # ------------------------------------------------------------------
    # 分页列表，支持 cluster 过滤
    # ------------------------------------------------------------------

    async def list(
        self,
        page: int = 1,
        page_size: int = 20,
        cluster_filter: str | None = None,
    ) -> list[dict]:
        try:
            query = select(Customer).where(Customer.is_active == True)  # noqa: E712
            if cluster_filter:
                query = query.where(Customer.cluster == cluster_filter)
            query = query.offset((page - 1) * page_size).limit(page_size)
            result = await self._db.execute(query)
            return [self._to_dict(c) for c in result.scalars().all()]
        except Exception as e:
            logger.warning("base_profile_list_failed", error=str(e))
            return []

    # ------------------------------------------------------------------
    # 内部：ORM → dict
    # ------------------------------------------------------------------

    def _to_dict(self, c: Customer) -> dict:
        return {
            "id": c.id,
            "name": c.name,
            "phone": c.phone,
            "age": c.age,
            "gender": c.gender,
            "allergy_history": c.allergy_history,
            "budget_min": c.budget_min,
            "budget_max": c.budget_max,
            "surgery_records": c.surgery_records,
            "lifecycle_stage": c.lifecycle_stage,
            "lead_score": c.lead_score,
            "cluster": c.cluster,
            "inferred_profile": c.inferred_profile,
            "created_at": str(c.created_at) if c.created_at else None,
        }
