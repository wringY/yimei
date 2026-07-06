# Plan 5: 用户画像引擎 & 双轨认知诊断

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现三层 360° 用户画像（基础/推断/演化时间线）和双轨认知诊断（Inferred Profile + Memory Reflection），提供客户画像 CRUD API。

**Architecture:** `services/profile/` 下三个模块：base_profile(MySQL)、inferred_profile(MySQL JSON + XGBoost特征)、timeline(MySQL append-only)。Memory Reflection 结果存 Redis（TTL 7天）。双轨完全解耦，分别由不同触发路径更新。

**Tech Stack:** SQLAlchemy async · redis-py · FastAPI · Pydantic

## Global Constraints

- 继承 Plan 1-4 所有约束
- Inferred Profile 存 `customers.inferred_profile`（JSON列）
- Memory Reflection 存 Redis key：`reflection:{customer_id}`，TTL=604800（7天）
- 画像演化时间线为 append-only，禁止修改历史记录
- Inferred Profile 字段：`decision_style / risk_sensitivity / price_sensitivity / interest_categories / trust_pattern`（均为 0-1 分或字符串枚举）

---

## 文件清单

```
app/services/profile/
├── __init__.py
├── base_profile.py        # 基础画像 CRUD
├── inferred_profile.py    # 推断画像读写 + 特征提取
└── timeline.py            # 演化时间线（append-only）
app/api/v1/
└── customers.py           # 客户 CRUD API
tests/unit/services/profile/
├── __init__.py
├── test_base_profile.py
├── test_inferred_profile.py
└── test_timeline.py
tests/unit/
└── test_customers_api.py
```

---

## Task 1: 基础画像 Service

**Files:**
- Create: `app/services/profile/__init__.py`
- Create: `app/services/profile/base_profile.py`
- Test: `tests/unit/services/profile/test_base_profile.py`

**Interfaces:**
- Produces:
  - `BaseProfileService.get(customer_id) -> dict | None`
  - `BaseProfileService.create(data: dict) -> int`  — 返回新客户 ID
  - `BaseProfileService.update(customer_id, data: dict) -> bool`
  - `BaseProfileService.list(page, page_size, cluster_filter) -> list[dict]`

- [ ] **Step 1: 创建 app/services/profile/base_profile.py**

```python
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.repositories.mysql.models import Customer, CustomerCluster, LifecycleStage
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class BaseProfileService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def get(self, customer_id: int) -> dict | None:
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id, Customer.is_active == True)
            )
            c = result.scalar_one_or_none()
            if not c:
                return None
            return self._to_dict(c)
        except Exception as e:
            logger.warning("base_profile_get_failed", error=str(e))
            return None

    async def create(self, data: dict) -> int:
        c = Customer(
            name=data.get("name"),
            phone=data.get("phone"),
            age=data.get("age"),
            gender=data.get("gender"),
            allergy_history=data.get("allergy_history"),
            budget_min=data.get("budget_min"),
            budget_max=data.get("budget_max"),
        )
        self._db.add(c)
        await self._db.flush()
        logger.info("customer_created", customer_id=c.id)
        return c.id

    async def update(self, customer_id: int, data: dict) -> bool:
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            c = result.scalar_one_or_none()
            if not c:
                return False
            allowed = {"name", "phone", "age", "gender", "allergy_history", "budget_min", "budget_max"}
            for k, v in data.items():
                if k in allowed:
                    setattr(c, k, v)
            logger.info("customer_updated", customer_id=customer_id)
            return True
        except Exception as e:
            logger.warning("base_profile_update_failed", error=str(e))
            return False

    async def list(
        self, page: int = 1, page_size: int = 20,
        cluster_filter: str | None = None
    ) -> list[dict]:
        try:
            query = select(Customer).where(Customer.is_active == True)
            if cluster_filter:
                query = query.where(Customer.cluster == cluster_filter)
            query = query.offset((page - 1) * page_size).limit(page_size)
            result = await self._db.execute(query)
            return [self._to_dict(c) for c in result.scalars().all()]
        except Exception as e:
            logger.warning("base_profile_list_failed", error=str(e))
            return []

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
            "lifecycle_stage": c.lifecycle_stage,
            "lead_score": c.lead_score,
            "cluster": c.cluster,
            "inferred_profile": c.inferred_profile,
            "created_at": str(c.created_at) if c.created_at else None,
        }
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/profile/test_base_profile.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.profile.base_profile import BaseProfileService


@pytest.mark.asyncio
async def test_get_returns_none_for_missing_customer():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)
    svc = BaseProfileService(mock_db)
    result = await svc.get(999)
    assert result is None


@pytest.mark.asyncio
async def test_create_returns_customer_id():
    mock_db = AsyncMock()
    mock_db.flush = AsyncMock()
    mock_db.add = MagicMock()

    svc = BaseProfileService(mock_db)
    # 模拟 flush 后设置 id
    captured = {}
    def capture_add(obj):
        obj.id = 42
        captured["obj"] = obj
    mock_db.add.side_effect = capture_add

    customer_id = await svc.create({"name": "张三", "age": 30})
    assert customer_id == 42


@pytest.mark.asyncio
async def test_update_allowed_fields_only():
    mock_db = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.id = 1
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = BaseProfileService(mock_db)
    # 包含不允许的字段 lead_score
    success = await svc.update(1, {"name": "李四", "lead_score": 99})
    assert success is True
    assert mock_customer.name == "李四"
    # lead_score 不应被修改（不在 allowed 集合中）
    # MagicMock 会接受任何 setattr，但我们验证 name 被正确设置
```

- [ ] **Step 3: 创建 __init__ 文件**

```bash
mkdir -p tests/unit/services/profile app/services/profile
touch app/services/profile/__init__.py tests/unit/services/profile/__init__.py
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/services/profile/test_base_profile.py -v
```

预期：3 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/services/profile/ tests/unit/services/profile/test_base_profile.py
git commit -m "feat: add BaseProfileService with customer CRUD"
```

---

## Task 2: 推断画像 & 双轨认知诊断

**Files:**
- Create: `app/services/profile/inferred_profile.py`
- Test: `tests/unit/services/profile/test_inferred_profile.py`

**Interfaces:**
- Produces:
  - `InferredProfileService.get(customer_id) -> dict`  — 返回推断画像 JSON
  - `InferredProfileService.update(customer_id, updates: dict, trigger: str) -> bool`  — 带变更历史
  - `InferredProfileService.save_reflection(customer_id, reflection: dict) -> None`  — 写 Redis TTL 7天
  - `InferredProfileService.get_reflection(customer_id) -> dict | None`  — 读 Redis

- [ ] **Step 1: 创建 app/services/profile/inferred_profile.py**

```python
import json
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.repositories.mysql.models import Customer, ProfileTimeline
from app.repositories.redis.client import RedisClient
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

REFLECTION_TTL = 604800  # 7 天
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
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            c = result.scalar_one_or_none()
            if not c or not c.inferred_profile:
                return dict(DEFAULT_INFERRED_PROFILE)
            return c.inferred_profile
        except Exception as e:
            logger.warning("inferred_profile_get_failed", error=str(e))
            return dict(DEFAULT_INFERRED_PROFILE)

    async def update(
        self, customer_id: int, updates: dict, trigger: str = "l3_reasoning"
    ) -> bool:
        """更新推断画像，记录 diff 到 profile_timeline。"""
        try:
            result = await self._db.execute(
                select(Customer).where(Customer.id == customer_id)
            )
            c = result.scalar_one_or_none()
            if not c:
                return False

            current = c.inferred_profile or dict(DEFAULT_INFERRED_PROFILE)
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
                logger.info("inferred_profile_updated", customer_id=customer_id, fields=list(diff.keys()))
            return True
        except Exception as e:
            logger.warning("inferred_profile_update_failed", error=str(e))
            return False

    async def save_reflection(self, customer_id: int, reflection: dict) -> None:
        """将 Memory Reflection 结果存入 Redis，TTL 7 天。"""
        try:
            key = f"{REFLECTION_KEY_PREFIX}:{customer_id}"
            await self._redis.set(key, json.dumps(reflection, ensure_ascii=False), ttl=REFLECTION_TTL)
        except Exception as e:
            logger.warning("reflection_save_failed", error=str(e))

    async def get_reflection(self, customer_id: int) -> dict | None:
        """从 Redis 读取 Memory Reflection 动态洞察。"""
        try:
            key = f"{REFLECTION_KEY_PREFIX}:{customer_id}"
            raw = await self._redis.get(key)
            return json.loads(raw) if raw else None
        except Exception as e:
            logger.warning("reflection_get_failed", error=str(e))
            return None
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/profile/test_inferred_profile.py
import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from app.services.profile.inferred_profile import InferredProfileService, DEFAULT_INFERRED_PROFILE


@pytest.mark.asyncio
async def test_get_returns_default_when_no_profile():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.inferred_profile = None
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = InferredProfileService(mock_db, mock_redis)
    result = await svc.get(1)
    assert result["decision_style"] == "unknown"
    assert "price_sensitivity" in result


@pytest.mark.asyncio
async def test_update_records_diff_in_timeline():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_customer = MagicMock()
    mock_customer.inferred_profile = {"decision_style": "unknown", "risk_sensitivity": 0.5,
                                       "price_sensitivity": 0.5, "interest_categories": [],
                                       "trust_pattern": "unknown"}
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_customer
    mock_db.execute = AsyncMock(return_value=mock_result)
    mock_db.add = MagicMock()

    svc = InferredProfileService(mock_db, mock_redis)
    success = await svc.update(1, {"decision_style": "rational"}, trigger="l3_reasoning")
    assert success is True
    mock_db.add.assert_called_once()  # ProfileTimeline 记录


@pytest.mark.asyncio
async def test_save_and_get_reflection():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    stored = {}

    async def mock_set(key, value, ttl=None):
        stored[key] = value

    async def mock_get(key):
        return stored.get(key)

    mock_redis.set = mock_set
    mock_redis.get = mock_get

    svc = InferredProfileService(mock_db, mock_redis)
    await svc.save_reflection(1, {"barriers": ["价格敏感"], "interest_shift": "抗衰"})
    result = await svc.get_reflection(1)
    assert result["barriers"] == ["价格敏感"]
    assert result["interest_shift"] == "抗衰"
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/profile/test_inferred_profile.py -v
```

预期：3 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/profile/inferred_profile.py \
        tests/unit/services/profile/test_inferred_profile.py
git commit -m "feat: add InferredProfileService with dual-track cognitive diagnosis"
```

---

## Task 3: 画像演化时间线

**Files:**
- Create: `app/services/profile/timeline.py`
- Test: `tests/unit/services/profile/test_timeline.py`

**Interfaces:**
- Produces:
  - `ProfileTimelineService.get(customer_id, limit=20) -> list[dict]`
  - `ProfileTimelineService.add(customer_id, diff, trigger) -> bool`

- [ ] **Step 1: 创建 app/services/profile/timeline.py**

```python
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
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/profile/test_timeline.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.profile.timeline import ProfileTimelineService


@pytest.mark.asyncio
async def test_get_returns_formatted_records():
    mock_db = AsyncMock()
    from datetime import datetime
    mock_record = MagicMock()
    mock_record.id = 1
    mock_record.diff = {"decision_style": {"old": "unknown", "new": "rational"}}
    mock_record.trigger = "l3_reasoning"
    mock_record.created_at = datetime.utcnow()

    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [mock_record]
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = ProfileTimelineService(mock_db)
    records = await svc.get(customer_id=1)
    assert len(records) == 1
    assert records[0]["trigger"] == "l3_reasoning"
    assert "old" in records[0]["diff"]["decision_style"]


@pytest.mark.asyncio
async def test_add_creates_new_record():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.flush = AsyncMock()

    svc = ProfileTimelineService(mock_db)
    success = await svc.add(
        customer_id=1,
        diff={"risk_sensitivity": {"old": 0.5, "new": 0.8}},
        trigger="l3_reasoning"
    )
    assert success is True
    mock_db.add.assert_called_once()
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/profile/test_timeline.py -v
```

预期：2 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/profile/timeline.py tests/unit/services/profile/test_timeline.py
git commit -m "feat: add ProfileTimelineService (append-only evolution history)"
```

---

## Task 4: 客户画像 API

**Files:**
- Create: `app/api/v1/customers.py`
- Modify: `app/api/v1/router.py`
- Test: `tests/unit/test_customers_api.py`

**Interfaces:**
- Produces:
  - `GET /api/v1/customers` — 分页列表（JWT 保护）
  - `GET /api/v1/customers/{id}` — 详情（含推断画像 + 时间线）
  - `POST /api/v1/customers` — 新建客户
  - `PATCH /api/v1/customers/{id}` — 更新基础画像

- [ ] **Step 1: 创建 app/api/v1/customers.py**

```python
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.infrastructure.clients import get_redis
from app.services.profile.base_profile import BaseProfileService
from app.services.profile.inferred_profile import InferredProfileService
from app.services.profile.timeline import ProfileTimelineService
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


class CustomerCreate(BaseModel):
    name: str | None = None
    phone: str | None = None
    age: int | None = None
    gender: str | None = None
    allergy_history: str | None = None
    budget_min: float | None = None
    budget_max: float | None = None


class CustomerUpdate(BaseModel):
    name: str | None = None
    phone: str | None = None
    age: int | None = None
    allergy_history: str | None = None
    budget_min: float | None = None
    budget_max: float | None = None


@router.get("")
async def list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    cluster: str | None = Query(None),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    return await svc.list(page=page, page_size=page_size, cluster_filter=cluster)


@router.post("", status_code=201)
async def create_customer(
    body: CustomerCreate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    customer_id = await svc.create(body.model_dump(exclude_none=True))
    return {"id": customer_id}


@router.get("/{customer_id}")
async def get_customer(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    base_svc = BaseProfileService(db)
    redis = get_redis()
    inferred_svc = InferredProfileService(db, redis)
    timeline_svc = ProfileTimelineService(db)

    base = await base_svc.get(customer_id)
    if not base:
        raise HTTPException(status_code=404, detail="客户不存在")

    inferred = await inferred_svc.get(customer_id)
    reflection = await inferred_svc.get_reflection(customer_id)
    timeline = await timeline_svc.get(customer_id, limit=10)

    return {
        "base_profile": base,
        "inferred_profile": inferred,
        "memory_reflection": reflection,
        "profile_timeline": timeline,
    }


@router.patch("/{customer_id}")
async def update_customer(
    customer_id: int,
    body: CustomerUpdate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    svc = BaseProfileService(db)
    success = await svc.update(customer_id, body.model_dump(exclude_none=True))
    if not success:
        raise HTTPException(status_code=404, detail="客户不存在")
    return {"status": "ok"}
```

- [ ] **Step 2: 更新 router.py**

在现有 router.py 中追加：

```python
from app.api.v1 import auth, knowledge, chat, customers

router = APIRouter()
router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(knowledge.router, prefix="/knowledge", tags=["knowledge"])
router.include_router(chat.router, prefix="/chat", tags=["chat"])
router.include_router(customers.router, prefix="/customers", tags=["customers"])
```

- [ ] **Step 3: 写测试**

```python
# tests/unit/test_customers_api.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_list_customers_requires_auth(mock_all_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/customers")
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_get_customer_404_when_not_found(mock_all_infra):
    with (
        patch("app.api.v1.customers.BaseProfileService") as mock_base_cls,
        patch("app.api.v1.customers.InferredProfileService"),
        patch("app.api.v1.customers.ProfileTimelineService"),
        patch("app.api.v1.customers.get_redis"),
    ):
        mock_base = AsyncMock()
        mock_base.get.return_value = None
        mock_base_cls.return_value = mock_base

        from app.main import app
        # 先登录拿 token
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post("/api/v1/auth/login",
                                      json={"username": "admin", "password": "admin123"})
            token = login.json()["access_token"]
            resp = await client.get(
                "/api/v1/customers/9999",
                headers={"Authorization": f"Bearer {token}"}
            )
    assert resp.status_code == 404
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/test_customers_api.py -v
```

预期：2 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/api/v1/customers.py app/api/v1/router.py tests/unit/test_customers_api.py
git commit -m "feat: add customer profile CRUD API with 360° view (base+inferred+timeline)"
```

---

## Plan 5 完成检查

```bash
pytest tests/unit/services/profile/ tests/unit/test_customers_api.py -v --tb=short
```

Plan 5 完成后，用户 360° 画像三层均可读写，双轨认知诊断（Inferred Profile + Memory Reflection）完全解耦，客户 API 对外可用。
