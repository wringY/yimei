from dataclasses import dataclass, field
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

IMPORTANCE_THRESHOLD = 0.3
EPISODIC_TTL_DAYS = 90
EPISODIC_COMPRESS_THRESHOLD = 50


@dataclass
class MemoryContext:
    """跨节点传递的记忆上下文，注入 AgentState。"""
    episodic: list[dict] = field(default_factory=list)    # 近期对话事件
    semantic: list[dict] = field(default_factory=list)    # 相关知识/偏好摘要
    procedural: dict = field(default_factory=dict)         # 行为模式计数
    factual: dict = field(default_factory=dict)            # 客观事实（姓名/过敏史等）

    def to_prompt_str(self) -> str:
        parts = []
        if self.factual:
            parts.append(f"【客户信息】{self.factual}")
        if self.episodic:
            recent = self.episodic[:5]
            parts.append("【近期对话记录】" + "; ".join(e.get("content", "") for e in recent))
        if self.semantic:
            parts.append("【偏好摘要】" + "; ".join(s.get("content", "") for s in self.semantic[:3]))
        if self.procedural:
            parts.append(f"【行为模式】{self.procedural}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# 重要性评分关键词（医美场景）
# ---------------------------------------------------------------------------

HIGH_IMPORTANCE_KEYWORDS = [
    "预约", "价格", "手术", "过敏", "禁忌", "副作用", "恢复期",
    "多少钱", "效果", "持续", "不适合", "想做", "决定",
]


def score_importance(content: str) -> float:
    """L1 规则评分：命中关键词越多，重要性越高（上限 1.0）。"""
    content_lower = content.lower()
    hits = sum(1 for kw in HIGH_IMPORTANCE_KEYWORDS if kw in content_lower)
    score = min(0.3 + hits * 0.1, 1.0)
    return round(score, 2)


# ---------------------------------------------------------------------------
# MemoryManager — 统一调度四类记忆
# ---------------------------------------------------------------------------

import asyncio


class MemoryManager:
    def __init__(
        self,
        episodic_svc,
        semantic_svc,
        procedural_svc,
        factual_svc,
    ):
        self._episodic = episodic_svc
        self._semantic = semantic_svc
        self._procedural = procedural_svc
        self._factual = factual_svc

    async def load(self, customer_id: int, session_id: str, query: str) -> MemoryContext:
        """并行加载四类记忆，聚合为 MemoryContext。"""
        try:
            episodic, semantic, procedural, factual = await asyncio.gather(
                self._episodic.load_recent(customer_id, limit=10),
                asyncio.to_thread(self._semantic.search, customer_id, query, top_k=5),
                self._procedural.get_all(customer_id),
                self._factual.get(customer_id),
            )
            return MemoryContext(
                episodic=episodic,
                semantic=semantic,
                procedural=procedural,
                factual=factual,
            )
        except Exception as e:
            logger.warning("memory_load_failed", customer_id=customer_id, error=str(e))
            return MemoryContext()

    async def save_episodic(
        self,
        customer_id: int,
        session_id: str,
        content: str,
        importance: float | None = None,
    ) -> bool:
        if importance is None:
            importance = score_importance(content)
        return await self._episodic.save(customer_id, session_id, content, importance)

    async def save_semantic(
        self,
        customer_id: int,
        content: str,
        importance: float | None = None,
    ) -> bool:
        if importance is None:
            importance = score_importance(content)
        return await asyncio.to_thread(self._semantic.save, customer_id, content, importance)

    async def increment_procedural(
        self, customer_id: int, key: str, amount: int = 1
    ) -> int:
        """递增程序记忆中的行为计数器。"""
        return await self._procedural.increment(customer_id, key, amount)

    async def update_factual(
        self, customer_id: int, updates: dict, trigger: str = "conversation"
    ) -> bool:
        """更新事实记忆（带冲突检测和变更历史）。"""
        return await self._factual.update(customer_id, updates, trigger)


async def build_memory_manager(db_session) -> MemoryManager:
    """请求级工厂：用给定 db session 构建四类记忆服务并组装 MemoryManager。

    由于 EpisodicMemoryService / FactualMemoryService 依赖请求级 AsyncSession，
    MemoryManager 不能做成进程级单例，需在每个请求中创建。
    """
    from app.services.memory.episodic import EpisodicMemoryService
    from app.services.memory.semantic import SemanticMemoryService
    from app.services.memory.procedural import ProceduralMemoryService
    from app.services.memory.factual import FactualMemoryService
    from app.infrastructure.clients import get_milvus_client, get_redis

    milvus = get_milvus_client()
    redis = get_redis()
    return MemoryManager(
        episodic_svc=EpisodicMemoryService(db_session),
        semantic_svc=SemanticMemoryService(milvus),
        procedural_svc=ProceduralMemoryService(redis),
        factual_svc=FactualMemoryService(db_session),
    )
