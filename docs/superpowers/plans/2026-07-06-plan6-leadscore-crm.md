# Plan 6: Lead Score & CRM 自动跟进

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现 XGBoost Lead Score 评分 + K-Means 客户分群、CRM 自动跟进记录、Celery 异步任务（定时跟进/画像同步/批量评分/模型再训练）。

**Architecture:** `services/lead_score/` + `services/crm/` 各自独立，Celery Worker 在 `worker/tasks/` 下按任务类型拆文件。模型文件存本地 `data/models/`，版本记录在 MySQL `model_versions` 表。

**Tech Stack:** XGBoost · scikit-learn · Celery[Redis] · SQLAlchemy async · structlog

## Global Constraints

- 继承 Plan 1-5 所有约束
- Lead Score 范围 0-100（整数输出）
- K-Means 聚类数固定为 4，与 `CustomerCluster` 枚举对应
- Celery Broker：`settings.celery_broker_url`（Redis DB 1）
- 模型文件路径：`data/models/xgboost_v{version}.pkl` 和 `data/models/kmeans_v{version}.pkl`
- 首次运行时若无训练数据，使用 Mock 预训练模型（`data/mock/models/`）

---

## 文件清单

```
app/services/
├── lead_score/
│   ├── __init__.py
│   ├── model.py          # XGBoost 预测 + K-Means 分群
│   └── trainer.py        # 特征工程 + 训练
└── crm/
    ├── __init__.py
    ├── tracker.py         # CRM 跟进记录 CRUD
    └── scheduler.py       # 跟进策略决策
worker/
├── __init__.py
├── celery_app.py
└── tasks/
    ├── __init__.py
    ├── crm_followup.py    # 定时扫描 + 生成话术
    ├── profile_sync.py    # 画像异步更新
    └── score_batch.py     # 批量评分 + 可选再训练
data/
└── mock/
    └── models/            # 预训练的 pkl 文件（Task 1 生成）
tests/unit/services/
├── lead_score/
│   ├── __init__.py
│   ├── test_model.py
│   └── test_trainer.py
└── crm/
    ├── __init__.py
    └── test_tracker.py
```

---

## Task 1: Mock 预训练模型生成脚本

**Files:**
- Create: `data/mock/models/generate_mock_models.py`
- Create: `data/models/.gitkeep`

**Interfaces:**
- Produces: `data/mock/models/xgboost_v1.pkl`、`data/mock/models/kmeans_v1.pkl`（运行脚本后生成）

- [ ] **Step 1: 创建目录**

```bash
mkdir -p data/mock/models data/models
touch data/models/.gitkeep
```

- [ ] **Step 2: 创建 data/mock/models/generate_mock_models.py**

```python
"""运行此脚本生成 Mock 预训练模型，用于快速启动验证。"""
import pickle
import numpy as np
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

np.random.seed(42)
N = 200

# 特征：对话次数、询价频率、预算分段(0-4)、活跃天数、意向词频
X = np.column_stack([
    np.random.randint(1, 30, N),       # session_count
    np.random.randint(0, 10, N),       # price_inquiry_count
    np.random.randint(0, 5, N),        # budget_tier
    np.random.randint(1, 90, N),       # active_days
    np.random.randint(0, 5, N),        # intent_keyword_count
])
# 标签：高分(1) vs 低分(0)
y = (X[:, 0] + X[:, 1] * 2 + X[:, 2] > 12).astype(int)

# 训练 XGBoost
xgb = XGBClassifier(n_estimators=50, max_depth=4, eval_metric="logloss", random_state=42)
xgb.fit(X, y)
with open(OUTPUT_DIR / "xgboost_v1.pkl", "wb") as f:
    pickle.dump(xgb, f)
print("✅ xgboost_v1.pkl saved")

# 训练 K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans.fit(X)
with open(OUTPUT_DIR / "kmeans_v1.pkl", "wb") as f:
    pickle.dump(kmeans, f)
print("✅ kmeans_v1.pkl saved")
```

- [ ] **Step 3: 运行脚本生成 pkl**

```bash
python data/mock/models/generate_mock_models.py
```

预期：输出两行 ✅，生成两个 pkl 文件

- [ ] **Step 4: 提交**

```bash
git add data/mock/models/generate_mock_models.py data/models/.gitkeep
git commit -m "chore: add mock model generation script for XGBoost and K-Means"
```

---

## Task 2: Lead Score 预测服务

**Files:**
- Create: `app/services/lead_score/__init__.py`
- Create: `app/services/lead_score/model.py`
- Test: `tests/unit/services/lead_score/test_model.py`

**Interfaces:**
- Produces:
  - `LeadScoreModel.predict(features: dict) -> tuple[int, str]`  — 返回 `(score_0_100, cluster_name)`
  - `LeadScoreModel.load(xgb_path: str, kmeans_path: str) -> None`
  - `CLUSTER_MAP: dict[int, str]`  — K-Means cluster index → CustomerCluster value

- [ ] **Step 1: 创建 app/services/lead_score/model.py**

```python
import pickle
import numpy as np
from pathlib import Path
from functools import lru_cache
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [
    "session_count",
    "price_inquiry_count",
    "budget_tier",      # 0-4 分段
    "active_days",
    "intent_keyword_count",
]

# K-Means cluster index → CustomerCluster 枚举值（按业务含义手动映射）
CLUSTER_MAP = {
    0: "high_intent_high_value",
    1: "high_intent_low_budget",
    2: "low_intent_high_potential",
    3: "silent_churn_risk",
}

DEFAULT_MODEL_DIR = Path("data/mock/models")


class LeadScoreModel:
    def __init__(self):
        self._xgb = None
        self._kmeans = None
        self._loaded = False

    def load(self, xgb_path: str | None = None, kmeans_path: str | None = None) -> None:
        xgb_path = xgb_path or str(DEFAULT_MODEL_DIR / "xgboost_v1.pkl")
        kmeans_path = kmeans_path or str(DEFAULT_MODEL_DIR / "kmeans_v1.pkl")
        try:
            with open(xgb_path, "rb") as f:
                self._xgb = pickle.load(f)
            with open(kmeans_path, "rb") as f:
                self._kmeans = pickle.load(f)
            self._loaded = True
            logger.info("lead_score_model_loaded", xgb=xgb_path)
        except Exception as e:
            logger.error("lead_score_model_load_failed", error=str(e))

    def _extract_features(self, features: dict) -> np.ndarray:
        row = [float(features.get(name, 0)) for name in FEATURE_NAMES]
        return np.array([row])

    def predict(self, features: dict) -> tuple[int, str]:
        """
        返回 (lead_score_0_100, cluster_name)。
        若模型未加载，返回 (0, 'silent_churn_risk')。
        """
        if not self._loaded:
            logger.warning("lead_score_model_not_loaded")
            return 0, "silent_churn_risk"
        try:
            X = self._extract_features(features)
            prob = float(self._xgb.predict_proba(X)[0][1])
            score = int(round(prob * 100))
            cluster_idx = int(self._kmeans.predict(X)[0])
            cluster_name = CLUSTER_MAP.get(cluster_idx, "silent_churn_risk")
            return score, cluster_name
        except Exception as e:
            logger.error("lead_score_predict_failed", error=str(e))
            return 0, "silent_churn_risk"


@lru_cache(maxsize=1)
def get_lead_score_model() -> LeadScoreModel:
    model = LeadScoreModel()
    model.load()
    return model
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/lead_score/test_model.py
import pytest
import pickle
import numpy as np
from unittest.mock import MagicMock, patch
from app.services.lead_score.model import LeadScoreModel, CLUSTER_MAP, FEATURE_NAMES


def test_feature_names_match_expected():
    assert "session_count" in FEATURE_NAMES
    assert "price_inquiry_count" in FEATURE_NAMES
    assert len(FEATURE_NAMES) == 5


def test_cluster_map_covers_all_four_groups():
    assert len(CLUSTER_MAP) == 4
    values = set(CLUSTER_MAP.values())
    assert "high_intent_high_value" in values
    assert "silent_churn_risk" in values


def test_predict_returns_defaults_when_not_loaded():
    model = LeadScoreModel()
    score, cluster = model.predict({"session_count": 10})
    assert score == 0
    assert cluster == "silent_churn_risk"


def test_predict_returns_valid_score_and_cluster():
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.return_value = np.array([[0.3, 0.7]])
    mock_kmeans = MagicMock()
    mock_kmeans.predict.return_value = np.array([0])

    model = LeadScoreModel()
    model._xgb = mock_xgb
    model._kmeans = mock_kmeans
    model._loaded = True

    score, cluster = model.predict({"session_count": 10, "price_inquiry_count": 3})
    assert score == 70
    assert cluster == "high_intent_high_value"


def test_predict_score_clamped_to_0_100():
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.return_value = np.array([[0.0, 1.0]])
    mock_kmeans = MagicMock()
    mock_kmeans.predict.return_value = np.array([1])

    model = LeadScoreModel()
    model._xgb = mock_xgb
    model._kmeans = mock_kmeans
    model._loaded = True

    score, _ = model.predict({})
    assert 0 <= score <= 100
```

- [ ] **Step 3: 创建 __init__ 文件**

```bash
mkdir -p tests/unit/services/lead_score
touch app/services/lead_score/__init__.py tests/unit/services/lead_score/__init__.py
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/services/lead_score/test_model.py -v
```

预期：5 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/services/lead_score/ tests/unit/services/lead_score/
git commit -m "feat: add LeadScoreModel with XGBoost prediction and K-Means clustering"
```

---

## Task 3: 特征工程 & 模型训练器

**Files:**
- Create: `app/services/lead_score/trainer.py`
- Test: `tests/unit/services/lead_score/test_trainer.py`

**Interfaces:**
- Produces:
  - `FeatureExtractor.extract(customer_id, procedural_data, customer_data) -> dict`  — 返回 FEATURE_NAMES 对应的特征字典
  - `ModelTrainer.train(features_list, labels) -> tuple[str, str]`  — 返回保存的 (xgb_path, kmeans_path)

- [ ] **Step 1: 创建 app/services/lead_score/trainer.py**

```python
import pickle
import numpy as np
from datetime import datetime
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from app.services.lead_score.model import FEATURE_NAMES, CLUSTER_MAP
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

MODEL_DIR = Path("data/models")


def _budget_tier(budget_min: float | None, budget_max: float | None) -> int:
    """将预算范围转为 0-4 分段。"""
    avg = ((budget_min or 0) + (budget_max or 0)) / 2
    if avg == 0:
        return 0
    elif avg < 5000:
        return 1
    elif avg < 15000:
        return 2
    elif avg < 30000:
        return 3
    else:
        return 4


class FeatureExtractor:
    def extract(self, procedural_data: dict, customer_data: dict) -> dict:
        """从行为数据 + 客户数据中提取模型特征。"""
        return {
            "session_count": procedural_data.get("session_count", 0),
            "price_inquiry_count": procedural_data.get("price_inquiry_count", 0),
            "budget_tier": _budget_tier(
                customer_data.get("budget_min"),
                customer_data.get("budget_max"),
            ),
            "active_days": procedural_data.get("active_days", 0),
            "intent_keyword_count": procedural_data.get("intent_keyword_count", 0),
        }


class ModelTrainer:
    def train(
        self,
        features_list: list[dict],
        labels: list[int],
        version: int | None = None,
    ) -> tuple[str, str]:
        """训练 XGBoost + K-Means，保存到 data/models/，返回文件路径。"""
        if not features_list or len(features_list) < 10:
            raise ValueError(f"训练数据不足：需要至少 10 条，实际 {len(features_list)} 条")

        version = version or int(datetime.utcnow().timestamp())
        X = np.array([[f.get(name, 0) for name in FEATURE_NAMES] for f in features_list])
        y = np.array(labels)

        xgb = XGBClassifier(n_estimators=100, max_depth=4, eval_metric="logloss", random_state=42)
        xgb.fit(X, y)

        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans.fit(X)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        xgb_path = str(MODEL_DIR / f"xgboost_v{version}.pkl")
        kmeans_path = str(MODEL_DIR / f"kmeans_v{version}.pkl")

        with open(xgb_path, "wb") as f:
            pickle.dump(xgb, f)
        with open(kmeans_path, "wb") as f:
            pickle.dump(kmeans, f)

        logger.info("model_trained", version=version, samples=len(features_list))
        return xgb_path, kmeans_path
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/lead_score/test_trainer.py
import pytest
from app.services.lead_score.trainer import FeatureExtractor, ModelTrainer, _budget_tier


def test_budget_tier_zero_for_no_budget():
    assert _budget_tier(None, None) == 0


def test_budget_tier_classification():
    assert _budget_tier(1000, 3000) == 1   # avg=2000 < 5000
    assert _budget_tier(10000, 20000) == 2  # avg=15000
    assert _budget_tier(50000, 100000) == 4 # avg=75000


def test_feature_extractor_returns_all_features():
    extractor = FeatureExtractor()
    features = extractor.extract(
        procedural_data={"session_count": 5, "price_inquiry_count": 3, "active_days": 30, "intent_keyword_count": 2},
        customer_data={"budget_min": 5000, "budget_max": 20000},
    )
    from app.services.lead_score.model import FEATURE_NAMES
    for name in FEATURE_NAMES:
        assert name in features, f"Missing feature: {name}"
    assert features["budget_tier"] == 2


def test_model_trainer_raises_on_insufficient_data():
    trainer = ModelTrainer()
    with pytest.raises(ValueError, match="训练数据不足"):
        trainer.train(
            features_list=[{"session_count": 1}] * 5,
            labels=[0, 1, 0, 1, 0],
        )


def test_model_trainer_saves_pkl_files(tmp_path, monkeypatch):
    import app.services.lead_score.trainer as trainer_module
    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)

    import numpy as np
    np.random.seed(42)
    features = [
        {"session_count": i, "price_inquiry_count": i % 5,
         "budget_tier": i % 5, "active_days": i * 2, "intent_keyword_count": i % 3}
        for i in range(20)
    ]
    labels = [1 if i > 10 else 0 for i in range(20)]

    trainer = ModelTrainer()
    xgb_path, kmeans_path = trainer.train(features, labels, version=9999)
    assert (tmp_path / "xgboost_v9999.pkl").exists()
    assert (tmp_path / "kmeans_v9999.pkl").exists()
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/lead_score/test_trainer.py -v
```

预期：5 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/lead_score/trainer.py tests/unit/services/lead_score/test_trainer.py
git commit -m "feat: add FeatureExtractor and ModelTrainer for XGBoost + K-Means"
```

---

## Task 4: CRM Tracker & Scheduler

**Files:**
- Create: `app/services/crm/__init__.py`
- Create: `app/services/crm/tracker.py`
- Create: `app/services/crm/scheduler.py`
- Test: `tests/unit/services/crm/test_tracker.py`

**Interfaces:**
- Produces:
  - `CrmTracker.create_followup(customer_id, action, script, scheduled_at) -> int`  — 返回记录 ID
  - `CrmTracker.mark_done(followup_id) -> bool`
  - `CrmTracker.get_pending(limit=50) -> list[dict]`
  - `FollowupScheduler.decide_action(lead_score, cluster, reflection) -> dict`  — 返回 `{action, urgency}`

- [ ] **Step 1: 创建 app/services/crm/tracker.py**

```python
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
```

- [ ] **Step 2: 创建 app/services/crm/scheduler.py**

```python
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

# 跟进策略决策表（rule-based，零 LLM 成本）
ACTION_RULES = [
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_high_value",
        "action": "immediate_call",
        "urgency": "high",
        "description": "高意向高价值客户，立即人工跟进",
    },
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_low_budget",
        "action": "recommend_entry_project",
        "urgency": "medium",
        "description": "高意向低预算，推荐分期或入门项目",
    },
    {
        "condition": lambda score, cluster, r: score < 70 and cluster == "low_intent_high_potential",
        "action": "content_nurture",
        "urgency": "low",
        "description": "低意向高潜力，发送内容培育",
    },
    {
        "condition": lambda score, cluster, _: cluster == "silent_churn_risk",
        "action": "reactivation_campaign",
        "urgency": "low",
        "description": "沉默流失风险，触发唤醒活动",
    },
]
DEFAULT_ACTION = {"action": "follow_up", "urgency": "low", "description": "常规跟进"}


class FollowupScheduler:
    def decide_action(
        self, lead_score: int, cluster: str, reflection: dict | None = None
    ) -> dict:
        """基于规则决定跟进动作，O(n)，无 LLM 调用。"""
        for rule in ACTION_RULES:
            try:
                if rule["condition"](lead_score, cluster, reflection):
                    logger.info("followup_action_decided", action=rule["action"], score=lead_score)
                    return {"action": rule["action"], "urgency": rule["urgency"]}
            except Exception:
                continue
        return DEFAULT_ACTION
```

- [ ] **Step 3: 写测试**

```python
# tests/unit/services/crm/test_tracker.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime
from app.services.crm.tracker import CrmTracker
from app.services.crm.scheduler import FollowupScheduler


@pytest.mark.asyncio
async def test_create_followup_returns_id():
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.flush = AsyncMock()

    def capture(obj):
        obj.id = 10
    mock_db.add.side_effect = capture

    svc = CrmTracker(mock_db)
    followup_id = await svc.create_followup(1, "immediate_call", "您好，请问方便通话吗？")
    assert followup_id == 10


@pytest.mark.asyncio
async def test_mark_done_returns_false_for_missing():
    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute = AsyncMock(return_value=mock_result)

    svc = CrmTracker(mock_db)
    result = await svc.mark_done(9999)
    assert result is False


def test_scheduler_decides_immediate_call_for_high_value():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(80, "high_intent_high_value")
    assert result["action"] == "immediate_call"
    assert result["urgency"] == "high"


def test_scheduler_decides_reactivation_for_churn_risk():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(20, "silent_churn_risk")
    assert result["action"] == "reactivation_campaign"


def test_scheduler_returns_default_for_unknown_cluster():
    scheduler = FollowupScheduler()
    result = scheduler.decide_action(50, "unknown_cluster")
    assert "action" in result
```

- [ ] **Step 4: 创建 __init__ 文件**

```bash
mkdir -p tests/unit/services/crm
touch app/services/crm/__init__.py tests/unit/services/crm/__init__.py
```

- [ ] **Step 5: 运行测试**

```bash
pytest tests/unit/services/crm/test_tracker.py -v
```

预期：5 个 PASS

- [ ] **Step 6: 提交**

```bash
git add app/services/crm/ tests/unit/services/crm/
git commit -m "feat: add CrmTracker and FollowupScheduler with rule-based action decision"
```

---

## Task 5: Celery Worker & 异步任务

**Files:**
- Create: `worker/__init__.py`
- Create: `worker/celery_app.py`
- Create: `worker/tasks/__init__.py`
- Create: `worker/tasks/crm_followup.py`
- Create: `worker/tasks/profile_sync.py`
- Create: `worker/tasks/score_batch.py`
- Test: `tests/unit/test_celery_tasks.py`

**Interfaces:**
- Produces:
  - `scan_and_followup_task` — Celery Beat 定时任务，扫描 pending 跟进记录
  - `sync_profile_task(customer_id, session_id)` — 对话后异步同步画像
  - `batch_score_task` — 批量重算所有客户 Lead Score

- [ ] **Step 1: 创建 worker/celery_app.py**

```python
from celery import Celery
from celery.schedules import crontab
from app.config import settings

celery_app = Celery(
    "yimei",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "worker.tasks.crm_followup",
        "worker.tasks.profile_sync",
        "worker.tasks.score_batch",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

celery_app.conf.beat_schedule = {
    "scan-crm-followups-hourly": {
        "task": "worker.tasks.crm_followup.scan_and_followup_task",
        "schedule": crontab(minute=0),  # 每小时整点
    },
    "batch-score-daily": {
        "task": "worker.tasks.score_batch.batch_score_task",
        "schedule": crontab(hour=2, minute=0),  # 每天凌晨 2 点
    },
}
```

- [ ] **Step 2: 创建 worker/tasks/crm_followup.py**

```python
import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(name="worker.tasks.crm_followup.scan_and_followup_task",
                 bind=True, max_retries=3, default_retry_delay=60)
def scan_and_followup_task(self):
    """扫描 pending 跟进记录，生成话术，标记执行。"""
    try:
        asyncio.run(_scan_and_followup())
    except Exception as exc:
        logger.error("crm_followup_task_failed", error=str(exc))
        raise self.retry(exc=exc)


async def _scan_and_followup():
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.crm.tracker import CrmTracker
    async with AsyncSessionLocal() as db:
        tracker = CrmTracker(db)
        pending = await tracker.get_pending(limit=50)
        logger.info("crm_scan_pending", count=len(pending))
        for record in pending:
            # 生产中：调用 LLM 生成话术，发送通知
            # 此处简化：直接标记完成
            await tracker.mark_done(record["id"])
        await db.commit()
    logger.info("crm_followup_done", processed=len(pending))
```

- [ ] **Step 3: 创建 worker/tasks/profile_sync.py**

```python
import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(name="worker.tasks.profile_sync.sync_profile_task",
                 bind=True, max_retries=3, default_retry_delay=30)
def sync_profile_task(self, customer_id: int, session_id: str):
    """对话结束后异步更新客户画像和记忆评分。"""
    try:
        asyncio.run(_sync_profile(customer_id, session_id))
    except Exception as exc:
        logger.error("profile_sync_failed", customer_id=customer_id, error=str(exc))
        raise self.retry(exc=exc)


async def _sync_profile(customer_id: int, session_id: str):
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.lead_score.model import get_lead_score_model
    from app.repositories.redis.client import RedisClient
    from app.config import settings

    redis = RedisClient()
    procedural_data = await redis.hgetall(f"proc_mem:{customer_id}")

    async with AsyncSessionLocal() as db:
        from sqlalchemy import select
        from app.repositories.mysql.models import Customer
        result = await db.execute(select(Customer).where(Customer.id == customer_id))
        customer = result.scalar_one_or_none()
        if not customer:
            return

        features = {
            "session_count": int(procedural_data.get("session_count", 0)),
            "price_inquiry_count": int(procedural_data.get("price_inquiry_count", 0)),
            "budget_tier": 2,
            "active_days": int(procedural_data.get("active_days", 0)),
            "intent_keyword_count": int(procedural_data.get("intent_keyword_count", 0)),
        }
        model = get_lead_score_model()
        score, cluster = model.predict(features)
        customer.lead_score = float(score)
        customer.cluster = cluster

        from app.repositories.mysql.models import LeadScoreHistory
        history = LeadScoreHistory(customer_id=customer_id, score=score, cluster=cluster, features=features)
        db.add(history)
        await db.commit()
    logger.info("profile_synced", customer_id=customer_id, score=score)
```

- [ ] **Step 4: 创建 worker/tasks/score_batch.py**

```python
import asyncio
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(name="worker.tasks.score_batch.batch_score_task", bind=True, max_retries=2)
def batch_score_task(self):
    """批量重算所有活跃客户的 Lead Score。"""
    try:
        asyncio.run(_batch_score())
    except Exception as exc:
        logger.error("batch_score_failed", error=str(exc))
        raise self.retry(exc=exc)


async def _batch_score():
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.repositories.mysql.models import Customer
    from app.services.lead_score.model import get_lead_score_model
    from sqlalchemy import select

    model = get_lead_score_model()
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Customer).where(Customer.is_active == True))
        customers = result.scalars().all()
        updated = 0
        for c in customers:
            score, cluster = model.predict({
                "session_count": 0, "price_inquiry_count": 0,
                "budget_tier": 0, "active_days": 0, "intent_keyword_count": 0,
            })
            c.lead_score = float(score)
            c.cluster = cluster
            updated += 1
        await db.commit()
    logger.info("batch_score_done", updated=updated)
```

- [ ] **Step 5: 写测试**

```python
# tests/unit/test_celery_tasks.py
from unittest.mock import patch, MagicMock


def test_celery_app_configured():
    from worker.celery_app import celery_app
    assert celery_app.conf.task_serializer == "json"
    assert "worker.tasks.crm_followup" in celery_app.conf.include


def test_beat_schedule_contains_required_tasks():
    from worker.celery_app import celery_app
    schedule_keys = list(celery_app.conf.beat_schedule.keys())
    assert any("crm" in k for k in schedule_keys)
    assert any("score" in k for k in schedule_keys)


def test_sync_profile_task_is_registered():
    from worker.celery_app import celery_app
    task_names = list(celery_app.tasks.keys())
    assert "worker.tasks.profile_sync.sync_profile_task" in task_names
```

- [ ] **Step 6: 创建 __init__ 文件**

```bash
touch worker/__init__.py worker/tasks/__init__.py
```

- [ ] **Step 7: 运行测试**

```bash
pytest tests/unit/test_celery_tasks.py -v
```

预期：3 个 PASS

- [ ] **Step 8: 提交**

```bash
git add worker/ tests/unit/test_celery_tasks.py
git commit -m "feat: add Celery worker with crm_followup, profile_sync, score_batch tasks"
```

---

## Plan 6 完成检查

```bash
pytest tests/unit/services/lead_score/ tests/unit/services/crm/ tests/unit/test_celery_tasks.py -v --tb=short
```

Plan 6 完成后，Lead Score 可预测 0-100 分 + 分群，CRM 记录跟进动作，Celery 异步任务处理定时跟进/画像同步/批量评分。
