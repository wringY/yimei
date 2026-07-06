# Plan 3: 四类认知记忆系统

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现四类认知记忆（情节/语义/程序/事实），由 MemoryManager 统一调度，支持重要性评分、压缩归纳、冲突消解、动态遗忘四大机制。

**Architecture:** `services/memory/` 下五个模块：episodic(MySQL)、semantic(Milvus)、procedural(Redis)、factual(MySQL)、manager(统一调度)。MemoryContext 是纯数据类，在 AgentState 中传递。

**Tech Stack:** SQLAlchemy async · pymilvus · redis-py async · structlog

## Global Constraints

- 继承 Plan 1 所有约束
- 情节记忆 TTL 默认 90 天（`EPISODIC_TTL_DAYS = 90`）
- 语义记忆 Milvus collection：`user_memories`（dim=1536）
- 重要性分数 0.0-1.0，低于 `IMPORTANCE_THRESHOLD = 0.3` 不写入情节/语义记忆
- 情节记忆超过 50 条时触发压缩（发 Celery 任务，此计划中用 stub）
- 所有记忆操作失败降级（不抛异常，记录 warning）

---

## 文件清单

```
app/services/memory/
├── __init__.py
├── episodic.py          # 情节记忆（MySQL）
├── semantic.py          # 语义记忆（Milvus）
├── procedural.py        # 程序记忆（Redis）
├── factual.py           # 事实记忆（MySQL Customer表）
├── manager.py           # MemoryManager + MemoryContext
tests/unit/services/memory/
├── __init__.py
├── test_episodic.py
├── test_semantic.py
├── test_procedural.py
└── test_manager.py
```

---

## Task 1: MemoryContext 数据类

**Files:**
- Create: `app/services/memory/__init__.py`
- Create: `app/services/memory/manager.py`（先定义 MemoryContext，后续补充 manager 逻辑）
- Test: `tests/unit/services/memory/test_manager.py`（先写 MemoryContext 测试）

**Interfaces:**
- Produces:
  - `MemoryContext` dataclass：`episodic: list[dict], semantic: list[dict], procedural: dict, factual: dict`
  - `MemoryContext.to_prompt_str() -> str`  — 格式化为 LLM prompt 片段

- [ ] **Step 1: 创建 app/services/memory/manager.py（MemoryContext 部分）**

```python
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
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/memory/test_manager.py
from app.services.memory.manager import MemoryContext


def test_memory_context_defaults_are_empty():
    ctx = MemoryContext()
    assert ctx.episodic == []
    assert ctx.semantic == []
    assert ctx.procedural == {}
    assert ctx.factual == {}


def test_to_prompt_str_includes_factual():
    ctx = MemoryContext(factual={"name": "张三", "age": 30})
    prompt = ctx.to_prompt_str()
    assert "张三" in prompt


def test_to_prompt_str_limits_episodic_to_5():
    ctx = MemoryContext(
        episodic=[{"content": f"事件{i}"} for i in range(10)]
    )
    prompt = ctx.to_prompt_str()
    assert "事件0" in prompt
    assert "事件9" not in prompt  # 只取前5条


def test_to_prompt_str_empty_context_returns_empty_string():
    ctx = MemoryContext()
    assert ctx.to_prompt_str() == ""
```

- [ ] **Step 3: 创建 __init__ 文件**

```bash
mkdir -p tests/unit/services/memory
touch app/services/memory/__init__.py tests/unit/services/memory/__init__.py
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/services/memory/test_manager.py -v
```

预期：4 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/services/memory/ tests/unit/services/memory/
git commit -m "feat: add MemoryContext dataclass with prompt formatting"
```

---

## Task 2: 情节记忆（EpisodicMemory - MySQL）

**Files:**
- Create: `app/services/memory/episodic.py`
- Test: `tests/unit/services/memory/test_episodic.py`

**Interfaces:**
- Produces:
  - `EpisodicMemoryService.save(customer_id, session_id, content, importance) -> bool`
  - `EpisodicMemoryService.load_recent(customer_id, limit=10) -> list[dict]`
  - `EpisodicMemoryService.count(customer_id) -> int`
  - `EpisodicMemoryService.expire_old() -> int`  — 删除过期记忆，返回删除数

- [ ] **Step 1: 创建 app/services/memory/episodic.py**

```python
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
            result = await self._db.execute(
                select(func.count()).where(EpisodicMemory.customer_id == customer_id)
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
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/memory/test_episodic.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.memory.episodic import EpisodicMemoryService


@pytest.mark.asyncio
async def test_save_rejects_low_importance():
    mock_db = AsyncMock()
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.1)
    assert result is False
    mock_db.add.assert_not_called()


@pytest.mark.asyncio
async def test_save_accepts_high_importance():
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.8)
    assert result is True
    mock_db.add.assert_called_once()


@pytest.mark.asyncio
async def test_save_fails_gracefully_on_db_error():
    mock_db = AsyncMock()
    mock_db.flush.side_effect = Exception("DB error")
    svc = EpisodicMemoryService(mock_db)
    result = await svc.save(1, "sess1", "内容", importance=0.9)
    assert result is False


@pytest.mark.asyncio
async def test_load_recent_returns_formatted_list():
    mock_db = AsyncMock()
    from unittest.mock import MagicMock
    from datetime import datetime, timedelta

    mock_mem = MagicMock()
    mock_mem.id = 1
    mock_mem.content = "询问玻尿酸价格"
    mock_mem.importance = 0.8
    mock_mem.created_at = datetime.utcnow()

    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [mock_mem]
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = EpisodicMemoryService(mock_db)
    result = await svc.load_recent(customer_id=1, limit=10)
    assert len(result) == 1
    assert result[0]["content"] == "询问玻尿酸价格"
    assert "importance" in result[0]
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/memory/test_episodic.py -v
```

预期：4 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/memory/episodic.py tests/unit/services/memory/test_episodic.py
git commit -m "feat: add EpisodicMemoryService with TTL and importance filtering"
```

---

## Task 3: 语义记忆（SemanticMemory - Milvus）

**Files:**
- Create: `app/services/memory/semantic.py`
- Test: `tests/unit/services/memory/test_semantic.py`

**Interfaces:**
- Produces:
  - `SemanticMemoryService.save(customer_id, content, importance) -> bool`
  - `SemanticMemoryService.search(customer_id, query, top_k=5) -> list[dict]`

- [ ] **Step 1: 创建 app/services/memory/semantic.py**

```python
from app.repositories.milvus.client import MilvusClient
from app.infrastructure.embeddings import get_embedder
from app.services.memory.manager import IMPORTANCE_THRESHOLD
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

COLLECTION = "user_memories"


class SemanticMemoryService:
    def __init__(self, milvus: MilvusClient):
        self._milvus = milvus

    def save(self, customer_id: int, content: str, importance: float = 0.5) -> bool:
        if importance < IMPORTANCE_THRESHOLD:
            return False
        try:
            embedder = get_embedder()
            vector = embedder.embed_one(content)
            self._milvus.insert(
                COLLECTION,
                [vector],
                [{"customer_id": customer_id, "content": content, "importance": importance}],
            )
            logger.info("semantic_memory_saved", customer_id=customer_id)
            return True
        except Exception as e:
            logger.warning("semantic_save_failed", error=str(e))
            return False

    def search(self, customer_id: int, query: str, top_k: int = 5) -> list[dict]:
        try:
            embedder = get_embedder()
            vector = embedder.embed_one(query)
            filter_expr = f"customer_id == {customer_id}"
            hits = self._milvus.search(COLLECTION, vector, top_k=top_k, filter_expr=filter_expr)
            return [
                {
                    "content": h.get("content", ""),
                    "importance": h.get("importance", 0),
                    "distance": h["distance"],
                }
                for h in hits
            ]
        except Exception as e:
            logger.warning("semantic_search_failed", error=str(e))
            return []
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/memory/test_semantic.py
import pytest
from unittest.mock import MagicMock, patch
from app.services.memory.semantic import SemanticMemoryService


def test_save_rejects_low_importance():
    mock_milvus = MagicMock()
    svc = SemanticMemoryService(mock_milvus)
    result = svc.save(1, "内容", importance=0.1)
    assert result is False
    mock_milvus.insert.assert_not_called()


def test_save_calls_milvus_insert_with_vector():
    mock_milvus = MagicMock()
    with patch("app.services.memory.semantic.get_embedder") as mock_emb_fn:
        mock_emb = MagicMock()
        mock_emb.embed_one.return_value = [0.1] * 1536
        mock_emb_fn.return_value = mock_emb
        svc = SemanticMemoryService(mock_milvus)
        result = svc.save(1, "客户偏好微创项目", importance=0.7)
        assert result is True
        mock_milvus.insert.assert_called_once()


def test_search_returns_formatted_hits():
    mock_milvus = MagicMock()
    mock_milvus.search.return_value = [
        {"content": "偏好微创", "importance": 0.7, "distance": 0.92, "customer_id": 1}
    ]
    with patch("app.services.memory.semantic.get_embedder") as mock_emb_fn:
        mock_emb = MagicMock()
        mock_emb.embed_one.return_value = [0.1] * 1536
        mock_emb_fn.return_value = mock_emb
        svc = SemanticMemoryService(mock_milvus)
        results = svc.search(1, "项目偏好")
        assert results[0]["content"] == "偏好微创"
        assert "distance" in results[0]


def test_search_returns_empty_on_error():
    mock_milvus = MagicMock()
    mock_milvus.search.side_effect = Exception("Milvus error")
    with patch("app.services.memory.semantic.get_embedder") as mock_emb_fn:
        mock_emb_fn.return_value = MagicMock(embed_one=MagicMock(return_value=[0.1]*1536))
        svc = SemanticMemoryService(mock_milvus)
        assert svc.search(1, "任意") == []
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/memory/test_semantic.py -v
```

预期：4 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/memory/semantic.py tests/unit/services/memory/test_semantic.py
git commit -m "feat: add SemanticMemoryService with Milvus vector storage"
```

---

## Task 4: 程序记忆 & 事实记忆

**Files:**
- Create: `app/services/memory/procedural.py`
- Create: `app/services/memory/factual.py`

**Interfaces:**
- Produces:
  - `ProceduralMemoryService.increment(customer_id, key) -> int`  — 计数行为模式
  - `ProceduralMemoryService.get_all(customer_id) -> dict`  — 获取所有行为计数
  - `FactualMemoryService.get(customer_id) -> dict`  — 获取客观事实（姓名、过敏史等）
  - `FactualMemoryService.update(customer_id, updates: dict) -> bool`  — 带冲突检测的更新

- [ ] **Step 1: 创建 app/services/memory/procedural.py**

```python
from app.repositories.redis.client import RedisClient
from app.infrastructure.monitoring import get_logger
import json

logger = get_logger(__name__)

PROCEDURAL_PREFIX = "proc_mem"


class ProceduralMemoryService:
    def __init__(self, redis: RedisClient):
        self._redis = redis

    def _key(self, customer_id: int) -> str:
        return f"{PROCEDURAL_PREFIX}:{customer_id}"

    async def increment(self, customer_id: int, key: str, amount: int = 1) -> int:
        try:
            data = await self.get_all(customer_id)
            data[key] = data.get(key, 0) + amount
            await self._redis.hset(self._key(customer_id), {key: str(data[key])})
            return data[key]
        except Exception as e:
            logger.warning("procedural_increment_failed", error=str(e))
            return 0

    async def get_all(self, customer_id: int) -> dict:
        try:
            raw = await self._redis.hgetall(self._key(customer_id))
            return {k: int(v) for k, v in raw.items()}
        except Exception as e:
            logger.warning("procedural_get_failed", error=str(e))
            return {}
```

- [ ] **Step 2: 创建 app/services/memory/factual.py**

```python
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
            }
        except Exception as e:
            logger.warning("factual_get_failed", error=str(e))
            return {}

    async def update(self, customer_id: int, updates: dict, trigger: str = "conversation") -> bool:
        """带冲突检测：记录变更历史，保留最新值。"""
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
                logger.info("factual_updated", customer_id=customer_id, fields=list(diff.keys()))
            return True
        except Exception as e:
            logger.warning("factual_update_failed", error=str(e))
            return False
```

- [ ] **Step 3: 写测试（合并在一个文件）**

```python
# tests/unit/services/memory/test_procedural_factual.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.memory.procedural import ProceduralMemoryService
from app.services.memory.factual import FactualMemoryService


@pytest.mark.asyncio
async def test_procedural_increment_accumulates():
    mock_redis = AsyncMock()
    mock_redis.hgetall.return_value = {"price_inquiry_count": "2"}
    mock_redis.hset = AsyncMock()
    svc = ProceduralMemoryService(mock_redis)
    count = await svc.increment(1, "price_inquiry_count")
    assert count == 3


@pytest.mark.asyncio
async def test_procedural_get_all_returns_int_values():
    mock_redis = AsyncMock()
    mock_redis.hgetall.return_value = {"price_inquiry_count": "5", "session_count": "3"}
    svc = ProceduralMemoryService(mock_redis)
    result = await svc.get_all(1)
    assert result["price_inquiry_count"] == 5
    assert isinstance(result["session_count"], int)


@pytest.mark.asyncio
async def test_factual_get_returns_dict():
    mock_db = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.name = "李四"
    mock_customer.age = 28
    mock_customer.gender = "女"
    mock_customer.allergy_history = None
    mock_customer.budget_min = 5000.0
    mock_customer.budget_max = 20000.0
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = FactualMemoryService(mock_db)
    data = await svc.get(1)
    assert data["name"] == "李四"
    assert data["age"] == 28


@pytest.mark.asyncio
async def test_factual_update_records_diff():
    mock_db = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.name = "李四"
    mock_customer.age = 28
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()

    svc = FactualMemoryService(mock_db)
    success = await svc.update(1, {"age": 29}, trigger="user_correction")
    assert success is True
    mock_db.add.assert_called_once()  # ProfileTimeline 记录
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/services/memory/test_procedural_factual.py -v
```

预期：4 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/services/memory/procedural.py app/services/memory/factual.py \
        tests/unit/services/memory/test_procedural_factual.py
git commit -m "feat: add ProceduralMemory (Redis) and FactualMemory (MySQL) services"
```

---

## Task 5: MemoryManager 统一调度

**Files:**
- Modify: `app/services/memory/manager.py`（补全 MemoryManager）
- Test: `tests/unit/services/memory/test_manager.py`（追加 MemoryManager 测试）

**Interfaces:**
- Produces:
  - `MemoryManager.load(customer_id, session_id, query) -> MemoryContext`
  - `MemoryManager.save_episodic(customer_id, session_id, content, importance)`
  - `MemoryManager.save_semantic(customer_id, content, importance)`
  - `MemoryManager.score_importance(content) -> float`  — 关键词权重评分（L1，零 LLM）

- [ ] **Step 1: 补全 app/services/memory/manager.py**

```python
# 在文件末尾追加 MemoryManager 类（MemoryContext 定义保持不变）

from app.services.memory.episodic import EpisodicMemoryService
from app.services.memory.semantic import SemanticMemoryService
from app.services.memory.procedural import ProceduralMemoryService
from app.services.memory.factual import FactualMemoryService

# 重要性评分关键词（医美场景）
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


class MemoryManager:
    def __init__(
        self,
        episodic_svc: EpisodicMemoryService,
        semantic_svc: SemanticMemoryService,
        procedural_svc: ProceduralMemoryService,
        factual_svc: FactualMemoryService,
    ):
        self._episodic = episodic_svc
        self._semantic = semantic_svc
        self._procedural = procedural_svc
        self._factual = factual_svc

    async def load(self, customer_id: int, session_id: str, query: str) -> MemoryContext:
        """并行加载四类记忆，聚合为 MemoryContext。"""
        import asyncio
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

    async def save_episodic(
        self, customer_id: int, session_id: str,
        content: str, importance: float | None = None
    ) -> bool:
        if importance is None:
            importance = score_importance(content)
        return await self._episodic.save(customer_id, session_id, content, importance)

    def save_semantic(
        self, customer_id: int, content: str, importance: float | None = None
    ) -> bool:
        if importance is None:
            importance = score_importance(content)
        return self._semantic.save(customer_id, content, importance)
```

- [ ] **Step 2: 追加 MemoryManager 测试**

```python
# 追加到 tests/unit/services/memory/test_manager.py

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.services.memory.manager import MemoryManager, MemoryContext, score_importance


def test_score_importance_high_for_price_inquiry():
    score = score_importance("这个玻尿酸多少钱？效果能持续多久？")
    assert score >= 0.5


def test_score_importance_low_for_greeting():
    score = score_importance("你好，我想了解一下")
    assert score < 0.5


@pytest.mark.asyncio
async def test_memory_manager_load_returns_context():
    mock_episodic = AsyncMock()
    mock_episodic.load_recent.return_value = [{"content": "上次问了玻尿酸"}]

    mock_semantic = MagicMock()
    mock_semantic.search.return_value = [{"content": "偏好微创项目", "distance": 0.9}]

    mock_procedural = AsyncMock()
    mock_procedural.get_all.return_value = {"price_inquiry_count": 3}

    mock_factual = AsyncMock()
    mock_factual.get.return_value = {"name": "张三", "age": 30}

    manager = MemoryManager(mock_episodic, mock_semantic, mock_procedural, mock_factual)
    ctx = await manager.load(customer_id=1, session_id="sess1", query="玻尿酸")

    assert isinstance(ctx, MemoryContext)
    assert ctx.episodic[0]["content"] == "上次问了玻尿酸"
    assert ctx.factual["name"] == "张三"
    assert ctx.procedural["price_inquiry_count"] == 3
```

- [ ] **Step 3: 运行全部记忆测试**

```bash
pytest tests/unit/services/memory/ -v
```

预期：全部 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/memory/manager.py tests/unit/services/memory/test_manager.py
git commit -m "feat: add MemoryManager with parallel load and importance scoring"
```

---

## Plan 3 完成检查

```bash
pytest tests/unit/services/memory/ -v --tb=short
```

Plan 3 完成后，四类记忆全部可用，MemoryManager 提供统一的 `load()` / `save_*()` 接口供 LangGraph 节点调用。
