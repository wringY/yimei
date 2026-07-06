"""InferredProfileService — 推断画像 & 双轨认知诊断服务。

职责：
- 读取 / 更新 customers.inferred_profile（JSON 列）
- 变更历史 append-only 写入 ProfileTimeline
- Memory Reflection 存入 Redis，TTL=604800（7天）
"""

import copy
import json
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.repositories.mysql.models import Customer, ProfileTimeline
from app.repositories.redis.client import RedisClient
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

REFLECTION_TTL = 604800  # 7 天
# Key 使用 customer_id（整型），与 AgentState.customer_id 一致
REFLECTION_KEY_PREFIX = "reflection"

DEFAULT_INFERRED_PROFILE = {
    "decision_style": "unknown",     # impulsive / rational / unknown
    "risk_sensitivity": 0.5,         # 0.0(低) - 1.0(高)
    "price_sensitivity": 0.5,        # 0.0(低) - 1.0(高)
    "interest_categories": [],       # ["抗衰", "塑形", "皮肤"]
    "trust_pattern": "unknown",      # relationship_first / evidence_first / unknown
}


class InferredProfileService:
    def __init__(self, db: AsyncSession, redis: RedisClient):
        self._db = db
        self._redis = redis

    async def get(self, customer_id: int) -> dict:
        """返回推断画像 JSON；客户不存在或画像为空时返回 DEFAULT_INFERRED_PROFILE 副本。"""
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            c = result.scalar_one_or_none()
            if not c or not c.inferred_profile:
                return copy.deepcopy(DEFAULT_INFERRED_PROFILE)
            return c.inferred_profile
        except Exception as e:
            logger.warning("inferred_profile_get_failed", error=str(e))
            return copy.deepcopy(DEFAULT_INFERRED_PROFILE)

    async def update(
        self, customer_id: int, updates: dict, trigger: str = "l3_reasoning"
    ) -> bool:
        """更新推断画像，记录 diff 到 profile_timeline。"""
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id, Customer.is_active == True)  # noqa: E712
            )
            c = result.scalar_one_or_none()
            if not c:
                return False

            current = dict(c.inferred_profile) if c.inferred_profile else copy.deepcopy(DEFAULT_INFERRED_PROFILE)
            diff = {}
            for k, v in updates.items():
                if k in DEFAULT_INFERRED_PROFILE and current.get(k) != v:
                    diff[k] = {"old": current.get(k), "new": v}
                    current[k] = v

            if diff:
                c.inferred_profile = current
                timeline = ProfileTimeline(
                    customer_id=customer_id, diff=diff, trigger=trigger
                )
                self._db.add(timeline)
                logger.info(
                    "inferred_profile_updated",
                    customer_id=customer_id,
                    fields=list(diff.keys()),
                )
            return True
        except Exception as e:
            logger.warning("inferred_profile_update_failed", error=str(e))
            return False

    async def save_reflection(self, customer_id: int, reflection: dict) -> None:
        """将 Memory Reflection 结果存入 Redis，TTL 7 天。

        Key 格式：reflection:{customer_id}（整型 DB 主键），与 AgentState.customer_id 一致。
        注意：AgentState.user_id 是字符串用户名，语义不同，不应混用。
        """
        try:
            key = f"{REFLECTION_KEY_PREFIX}:{customer_id}"
            await self._redis.set(
                key, json.dumps(reflection, ensure_ascii=False), ttl=REFLECTION_TTL
            )
        except Exception as e:
            logger.warning("reflection_save_failed", error=str(e))

    async def get_reflection(self, customer_id: int) -> dict | None:
        """从 Redis 读取 Memory Reflection 动态洞察。

        Key 格式：reflection:{customer_id}（整型 DB 主键），与 save_reflection 保持一致。
        """
        try:
            key = f"{REFLECTION_KEY_PREFIX}:{customer_id}"
            raw = await self._redis.get(key)
            return json.loads(raw) if raw else None
        except Exception as e:
            logger.warning("reflection_get_failed", error=str(e))
            return None
