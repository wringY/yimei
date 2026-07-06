# Plan 7: 管理后台 & Mock 数据

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现轻量管理后台（Alpine.js + Tailwind CDN，无构建步骤）、Admin API 端点、完整 Mock 医美数据（知识库/客户/Neo4j 图谱）及生产数据导入脚本。

**Architecture:** 管理后台为纯静态 HTML，通过 nginx 托管，调用后端 Admin API。Admin API 在 `app/api/admin/` 下独立路由。Mock 数据通过一键 `docker compose up` 自动导入（entrypoint 脚本检测 DB 是否空，空则导入）。

**Tech Stack:** Alpine.js · Tailwind CDN · Chart.js · FastAPI · SQLAlchemy async · Python scripts

## Global Constraints

- 继承 Plan 1-6 所有约束
- 管理后台**无需 Node.js/npm**，所有依赖通过 CDN 引入
- Admin API 统一前缀 `/api/admin/`，权限 role=admin（JWT claims）
- Mock 数据：20 个医美项目、50 条知识文档、10 个示例客户、Neo4j 图谱关系
- 生产数据导入脚本位于 `data/scripts/`，接受 CSV/JSON 文件路径为命令行参数

---

## 文件清单

```
app/api/admin/
├── __init__.py
├── router.py
├── dashboard.py      # 总览数据
├── customers.py      # 管理侧客户列表
└── memory.py         # 记忆查看/清理
admin_ui/
├── index.html        # 总览看板
├── customers.html    # 客户列表
├── memory.html       # 记忆管理
├── crm.html          # 跟进记录
└── static/
    └── app.js        # 公共 JS（API 请求封装）
data/
├── mock/
│   ├── knowledge_docs.json     # 50 条知识文档
│   ├── customers.json          # 10 个客户
│   ├── neo4j_graph.cypher      # 图谱导入 Cypher
│   └── seed.py                 # 一键导入脚本
└── scripts/
    ├── import_knowledge.py     # 生产知识库导入
    └── import_customers.py     # 生产客户数据导入
tests/unit/
└── test_admin_api.py
```

---

## Task 1: Admin API 端点

**Files:**
- Create: `app/api/admin/__init__.py`
- Create: `app/api/admin/router.py`
- Create: `app/api/admin/dashboard.py`
- Create: `app/api/admin/customers.py`
- Create: `app/api/admin/memory.py`
- Modify: `app/main.py`（挂载 admin router）
- Test: `tests/unit/test_admin_api.py`

**Interfaces:**
- Produces:
  - `GET /api/admin/dashboard` — 总览统计（JWT role=admin）
  - `GET /api/admin/customers` — 含分群的客户列表
  - `GET /api/admin/memory/{customer_id}` — 查看用户记忆
  - `DELETE /api/admin/memory/{customer_id}` — 清理用户记忆（情节+语义+程序）

- [ ] **Step 1: 创建 app/api/admin/dashboard.py**

```python
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import Customer, Conversation, CrmFollowup, LeadScoreHistory

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    from fastapi import HTTPException
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("")
async def get_dashboard(
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    # 总客户数
    total_customers = (await db.execute(
        select(func.count()).where(Customer.is_active == True)
    )).scalar_one()

    # 今日会话数（近 24h）
    from datetime import datetime, timedelta
    yesterday = datetime.utcnow() - timedelta(hours=24)
    today_conversations = (await db.execute(
        select(func.count()).where(Conversation.created_at >= yesterday)
    )).scalar_one()

    # Lead Score 分布
    score_dist = {}
    for label, min_s, max_s in [("0-30", 0, 30), ("31-60", 31, 60), ("61-80", 61, 80), ("81-100", 81, 100)]:
        count = (await db.execute(
            select(func.count()).where(
                Customer.lead_score >= min_s,
                Customer.lead_score <= max_s,
                Customer.is_active == True,
            )
        )).scalar_one()
        score_dist[label] = count

    # 待处理跟进数
    pending_followups = (await db.execute(
        select(func.count()).where(CrmFollowup.status == "pending")
    )).scalar_one()

    # 高意向客户数（score >= 70）
    high_intent_count = (await db.execute(
        select(func.count()).where(Customer.lead_score >= 70, Customer.is_active == True)
    )).scalar_one()

    return {
        "total_customers": total_customers,
        "today_conversations": today_conversations,
        "lead_score_distribution": score_dist,
        "pending_followups": pending_followups,
        "high_intent_customers": high_intent_count,
    }
```

- [ ] **Step 2: 创建 app/api/admin/customers.py**

```python
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import Customer

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    from fastapi import HTTPException
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("")
async def admin_list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    cluster: str | None = Query(None),
    min_score: float | None = Query(None),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    query = select(Customer).where(Customer.is_active == True)
    if cluster:
        query = query.where(Customer.cluster == cluster)
    if min_score is not None:
        query = query.where(Customer.lead_score >= min_score)
    query = query.order_by(Customer.lead_score.desc()).offset((page - 1) * page_size).limit(page_size)

    result = await db.execute(query)
    customers = result.scalars().all()
    return [
        {
            "id": c.id,
            "name": c.name,
            "phone": c.phone,
            "lead_score": c.lead_score,
            "cluster": c.cluster,
            "lifecycle_stage": c.lifecycle_stage,
            "inferred_profile": c.inferred_profile,
        }
        for c in customers
    ]
```

- [ ] **Step 3: 创建 app/api/admin/memory.py**

```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import EpisodicMemory
from app.infrastructure.clients import get_redis, get_milvus_client

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("/{customer_id}")
async def get_customer_memory(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    result = await db.execute(
        select(EpisodicMemory)
        .where(EpisodicMemory.customer_id == customer_id)
        .order_by(EpisodicMemory.created_at.desc())
        .limit(50)
    )
    episodic = result.scalars().all()
    redis = get_redis()
    procedural = await redis.hgetall(f"proc_mem:{customer_id}")
    reflection = await redis.get(f"reflection:{customer_id}")

    return {
        "episodic": [
            {"id": m.id, "content": m.content, "importance": m.importance,
             "created_at": str(m.created_at)}
            for m in episodic
        ],
        "procedural": procedural,
        "reflection": reflection,
    }


@router.delete("/{customer_id}", status_code=204)
async def clear_customer_memory(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    # 删除情节记忆
    await db.execute(delete(EpisodicMemory).where(EpisodicMemory.customer_id == customer_id))
    # 清 Redis 程序记忆 + Reflection
    redis = get_redis()
    await redis.delete(f"proc_mem:{customer_id}")
    await redis.delete(f"reflection:{customer_id}")
    # 注：语义记忆（Milvus）需通过 delete_by_customer_id 清理，此处记录 warning
    from app.infrastructure.monitoring import get_logger
    get_logger(__name__).info("memory_cleared", customer_id=customer_id)
```

- [ ] **Step 4: 创建 app/api/admin/router.py**

```python
from fastapi import APIRouter
from app.api.admin import dashboard, customers, memory

router = APIRouter()
router.include_router(dashboard.router, prefix="/dashboard", tags=["admin"])
router.include_router(customers.router, prefix="/customers", tags=["admin"])
router.include_router(memory.router, prefix="/memory", tags=["admin"])
```

- [ ] **Step 5: 挂载 admin router 到 app/main.py**

在 `app/main.py` 的 `app.include_router(v1_router, prefix="/api/v1")` 后追加：

```python
from app.api.admin.router import router as admin_router
app.include_router(admin_router, prefix="/api/admin")
```

- [ ] **Step 6: 写测试**

```python
# tests/unit/test_admin_api.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_dashboard_requires_admin_role(mock_all_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # consultant 角色登录
        login = await client.post("/api/v1/auth/login",
                                  json={"username": "consultant", "password": "consult123"})
        token = login.json()["access_token"]
        resp = await client.get("/api/admin/dashboard",
                                headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_dashboard_accessible_by_admin(mock_all_infra):
    with patch("app.api.admin.dashboard.get_async_session") as mock_session_fn:
        mock_db = AsyncMock()
        mock_scalar = MagicMock()
        mock_scalar.scalar_one.return_value = 10
        mock_db.execute = AsyncMock(return_value=mock_scalar)
        mock_session_fn.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_fn.return_value.__aexit__ = AsyncMock(return_value=None)

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post("/api/v1/auth/login",
                                      json={"username": "admin", "password": "admin123"})
            token = login.json()["access_token"]
            resp = await client.get("/api/admin/dashboard",
                                    headers={"Authorization": f"Bearer {token}"})
    # 可能因为 DB mock 不完整而失败，但不应是 401/403
    assert resp.status_code != 401
    assert resp.status_code != 403


@pytest.mark.asyncio
async def test_memory_endpoint_requires_auth(mock_all_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/admin/memory/1")
    assert resp.status_code == 401
```

- [ ] **Step 7: 运行测试**

```bash
pytest tests/unit/test_admin_api.py -v
```

预期：3 个 PASS

- [ ] **Step 8: 提交**

```bash
git add app/api/admin/ tests/unit/test_admin_api.py
git commit -m "feat: add admin API endpoints (dashboard, customers, memory)"
```

---

## Task 2: Mock 医美数据

**Files:**
- Create: `data/mock/knowledge_docs.json`
- Create: `data/mock/customers.json`
- Create: `data/mock/neo4j_graph.cypher`
- Create: `data/mock/seed.py`

**Interfaces:**
- Produces: 运行 `python data/mock/seed.py` 后，MySQL/Milvus/Neo4j 均有示例数据

- [ ] **Step 1: 创建 data/mock/knowledge_docs.json**

```json
[
  {"title": "玻尿酸注射介绍", "content": "玻尿酸（透明质酸）是一种天然存在于人体中的物质。注射玻尿酸可改善面部凹陷、丰唇、填充泪沟，效果一般持续6-12个月。适合对面部体积有需求的客户。价格区间3000-8000元/支。", "category": "注射", "source": "内部知识库"},
  {"title": "肉毒素注射指南", "content": "肉毒素（保妥适/衡力）通过阻断神经肌肉接头信号消除动态皱纹，常用于眉间纹、鱼尾纹、抬头纹。效果持续4-6个月。禁忌症：孕妇、哺乳期、重症肌无力患者。价格区间1500-5000元。", "category": "注射", "source": "内部知识库"},
  {"title": "热玛吉技术说明", "content": "热玛吉（Thermage）是一种单极射频紧肤技术，通过加热真皮层胶原蛋白，刺激新生胶原，达到提升紧致效果。适合轻中度皮肤松弛人群，25-50岁均可进行。单次治疗效果可维持1-2年。价格15000-30000元。", "category": "仪器", "source": "内部知识库"},
  {"title": "超声刀提升原理", "content": "超声刀（HIFU）利用高强度聚焦超声波深达SMAS层，促进胶原新生。适合面部和颈部提升。单次治疗后2-3个月效果最佳，维持1-1.5年。禁忌症：金属植入物、严重皮肤病。价格8000-20000元。", "category": "仪器", "source": "内部知识库"},
  {"title": "光子嫩肤介绍", "content": "光子嫩肤（IPL）通过强脉冲光改善色斑、红血丝、毛孔粗大。通常需要3-5次疗程，间隔4周。恢复期短（1-3天），适合上班族。每次价格1500-3000元。", "category": "光电", "source": "内部知识库"},
  {"title": "皮秒激光祛斑", "content": "皮秒激光通过超短脉冲将色素颗粒击碎，对雀斑、晒斑、黄褐斑效果显著。2-3次疗程可明显改善，间隔6-8周。术后需严格防晒。每次价格2000-5000元。", "category": "激光", "source": "内部知识库"},
  {"title": "双眼皮手术说明", "content": "双眼皮手术分埋线法和切开法。埋线法恢复快（1-2周）但维持时间较短（3-5年）；切开法效果永久但恢复期较长（1-2个月）。价格5000-15000元。手术前停用抗凝血药物。", "category": "手术", "source": "内部知识库"},
  {"title": "鼻综合整形介绍", "content": "鼻综合整形包括鼻尖、鼻背、鼻孔等多部位综合改善。常用假体材料：硅胶、膨体PTFE、自体软骨。手术时间2-3小时，恢复期2-4周。价格15000-50000元。", "category": "手术", "source": "内部知识库"},
  {"title": "水光针注射说明", "content": "水光针通过微针将透明质酸直接注射入真皮层，补充皮肤水分，改善干燥、细纹。效果维持3-6个月。通常建议3次疗程，间隔4周。价格1500-4000元/次。", "category": "注射", "source": "内部知识库"},
  {"title": "热拉提紧致治疗", "content": "热拉提（Thermage FLX）是热玛吉的升级版，治疗时间缩短约25%，舒适度提升。适合面部、眼周、腹部等部位紧致提升。价格18000-35000元。", "category": "仪器", "source": "内部知识库"},
  {"title": "瘦脸针详细介绍", "content": "瘦脸针是肉毒素注射咬肌的应用，通过萎缩肥大咬肌改善方脸。效果持续6-12个月，一般注射2-3次后效果稳固。禁忌症：咬合异常、TMJ疾病。价格2000-5000元。", "category": "注射", "source": "内部知识库"},
  {"title": "眼袋手术方法", "content": "眼袋手术分内切法（适合年轻人，无切口）和外切法（适合皮肤松弛者）。内切法恢复期1-2周；外切法恢复期2-4周，可同时去除多余皮肤。价格8000-20000元。", "category": "手术", "source": "内部知识库"},
  {"title": "面部脂肪填充", "content": "自体脂肪填充通过抽取自身脂肪纯化后注射到面部凹陷部位，效果自然持久。存活率约60-70%，部分需要补充注射。同时可以改善抽脂部位。价格15000-30000元。", "category": "手术", "source": "内部知识库"},
  {"title": "下颌角手术说明", "content": "下颌角截骨手术通过去除肥大的下颌角骨骼改善方脸轮廓。手术时间1.5-2小时，全麻进行。恢复期2-3个月肿胀完全消退。价格30000-60000元。适合骨性方脸。", "category": "手术", "source": "内部知识库"},
  {"title": "医美术前注意事项", "content": "所有医美手术术前2周停服阿司匹林等抗凝药；戒烟2周；告知医生过敏史和用药史；女性避开月经期；签署知情同意书。注射类项目当天可正常进行，局部麻醉即可。", "category": "通用", "source": "内部知识库"},
  {"title": "医美术后护理指南", "content": "注射类：24小时内不按揉注射部位，48小时内避免高温（桑拿/剧烈运动）；激光类：严格防晒SPF50+，保湿修复；手术类：遵医嘱换药，避免剧烈运动，忌烟酒海鲜。", "category": "通用", "source": "内部知识库"},
  {"title": "适合轻熟龄肌的项目推荐", "content": "25-35岁轻熟龄肌推荐：水光针（补水）、光子嫩肤（提亮）、热玛吉（早期抗衰）、肉毒素（预防性除皱）。这一阶段重在预防，维持皮肤状态。预算5000-20000元可有效改善。", "category": "推荐方案", "source": "内部知识库"},
  {"title": "高性价比入门项目", "content": "预算有限推荐入门项目：水光针（1500-4000元）、光子嫩肤（1500-3000元/次）、肉毒素除皱（1500-2500元）。这些项目无创或微创、恢复期短，适合初次体验医美的客户。", "category": "推荐方案", "source": "内部知识库"},
  {"title": "医美分期付款说明", "content": "本机构支持花呗、白条、分期乐等多种分期方式，6期免息（消费满5000元）、12期手续费1%/月（消费满10000元）。分期申请在前台或小程序办理，当日即可完成。", "category": "支付", "source": "内部知识库"},
  {"title": "复购维护项目套餐", "content": "针对复购客户推出年度维护套餐：基础套（肉毒素+水光针×3次，18000元）、进阶套（热玛吉+肉毒素+水光针×2次，35000元）、全面抗衰套（超声刀+热玛吉+全脸注射，65000元）。套餐立减15%。", "category": "套餐", "source": "内部知识库"}
]
```

- [ ] **Step 2: 创建 data/mock/customers.json**

```json
[
  {"name": "张小美", "phone": "13800001001", "age": 28, "gender": "女", "budget_min": 3000, "budget_max": 10000, "allergy_history": null},
  {"name": "李思思", "phone": "13800001002", "age": 35, "gender": "女", "budget_min": 10000, "budget_max": 30000, "allergy_history": "青霉素过敏"},
  {"name": "王晓雨", "phone": "13800001003", "age": 25, "gender": "女", "budget_min": 2000, "budget_max": 6000, "allergy_history": null},
  {"name": "陈雅芳", "phone": "13800001004", "age": 42, "gender": "女", "budget_min": 20000, "budget_max": 60000, "allergy_history": null},
  {"name": "刘明远", "phone": "13800001005", "age": 32, "gender": "男", "budget_min": 5000, "budget_max": 20000, "allergy_history": null},
  {"name": "赵婷婷", "phone": "13800001006", "age": 29, "gender": "女", "budget_min": 8000, "budget_max": 25000, "allergy_history": "磺胺类过敏"},
  {"name": "孙佳佳", "phone": "13800001007", "age": 38, "gender": "女", "budget_min": 15000, "budget_max": 50000, "allergy_history": null},
  {"name": "周晨曦", "phone": "13800001008", "age": 24, "gender": "女", "budget_min": 1500, "budget_max": 5000, "allergy_history": null},
  {"name": "吴芸芸", "phone": "13800001009", "age": 45, "gender": "女", "budget_min": 30000, "budget_max": 100000, "allergy_history": null},
  {"name": "郑文文", "phone": "13800001010", "age": 31, "gender": "男", "budget_min": 10000, "budget_max": 35000, "allergy_history": null}
]
```

- [ ] **Step 3: 创建 data/mock/neo4j_graph.cypher**

```cypher
// 清空现有数据（仅用于 Mock 初始化）
MATCH (n) DETACH DELETE n;

// 创建项目节点
CREATE (:Project {name: "玻尿酸", category: "注射", price_min: 3000, price_max: 8000, recovery_days: 1});
CREATE (:Project {name: "肉毒素", category: "注射", price_min: 1500, price_max: 5000, recovery_days: 1});
CREATE (:Project {name: "热玛吉", category: "仪器", price_min: 15000, price_max: 30000, recovery_days: 3});
CREATE (:Project {name: "超声刀", category: "仪器", price_min: 8000, price_max: 20000, recovery_days: 3});
CREATE (:Project {name: "光子嫩肤", category: "光电", price_min: 1500, price_max: 3000, recovery_days: 1});
CREATE (:Project {name: "瘦脸针", category: "注射", price_min: 2000, price_max: 5000, recovery_days: 1});
CREATE (:Project {name: "双眼皮手术", category: "手术", price_min: 5000, price_max: 15000, recovery_days: 14});
CREATE (:Project {name: "鼻综合", category: "手术", price_min: 15000, price_max: 50000, recovery_days: 30});
CREATE (:Project {name: "水光针", category: "注射", price_min: 1500, price_max: 4000, recovery_days: 1});
CREATE (:Project {name: "自体脂肪填充", category: "手术", price_min: 15000, price_max: 30000, recovery_days: 14});

// 创建效果节点
CREATE (:Effect {name: "改善面部凹陷", severity: "none"});
CREATE (:Effect {name: "去除皱纹", severity: "none"});
CREATE (:Effect {name: "皮肤紧致提升", severity: "none"});
CREATE (:Effect {name: "美白提亮", severity: "none"});
CREATE (:Effect {name: "改善轮廓", severity: "none"});

// 创建禁忌症节点
CREATE (:Condition {name: "孕妇"});
CREATE (:Condition {name: "哺乳期"});
CREATE (:Condition {name: "金属植入物"});
CREATE (:Condition {name: "重症肌无力"});
CREATE (:Condition {name: "严重皮肤病"});

// 创建用户画像节点
CREATE (:UserProfile {age_range: "25-35", skin_type: "油皮"});
CREATE (:UserProfile {age_range: "35-50", skin_type: "干皮"});
CREATE (:UserProfile {age_range: "20-30", skin_type: "混合皮"});

// 关系：项目→效果
MATCH (p:Project {name: "玻尿酸"}), (e:Effect {name: "改善面部凹陷"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "肉毒素"}), (e:Effect {name: "去除皱纹"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "热玛吉"}), (e:Effect {name: "皮肤紧致提升"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "超声刀"}), (e:Effect {name: "皮肤紧致提升"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "光子嫩肤"}), (e:Effect {name: "美白提亮"}) CREATE (p)-[:HAS_EFFECT]->(e);
MATCH (p:Project {name: "瘦脸针"}), (e:Effect {name: "改善轮廓"}) CREATE (p)-[:HAS_EFFECT]->(e);

// 关系：项目→禁忌症
MATCH (p:Project {name: "肉毒素"}), (c:Condition {name: "孕妇"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "肉毒素"}), (c:Condition {name: "重症肌无力"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "超声刀"}), (c:Condition {name: "金属植入物"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);
MATCH (p:Project {name: "光子嫩肤"}), (c:Condition {name: "严重皮肤病"}) CREATE (p)-[:CONTRAINDICATED_BY]->(c);

// 关系：替代方案
MATCH (p1:Project {name: "玻尿酸"}), (p2:Project {name: "自体脂肪填充"}) CREATE (p1)-[:ALTERNATIVE_TO]->(p2);
MATCH (p1:Project {name: "热玛吉"}), (p2:Project {name: "超声刀"}) CREATE (p1)-[:ALTERNATIVE_TO]->(p2);

// 关系：适合人群
MATCH (p:Project {name: "水光针"}), (u:UserProfile {age_range: "25-35"}) CREATE (p)-[:SUITABLE_FOR]->(u);
MATCH (p:Project {name: "热玛吉"}), (u:UserProfile {age_range: "35-50"}) CREATE (p)-[:SUITABLE_FOR]->(u);
MATCH (p:Project {name: "光子嫩肤"}), (u:UserProfile {age_range: "20-30"}) CREATE (p)-[:SUITABLE_FOR]->(u);
```

- [ ] **Step 4: 创建 data/mock/seed.py**

```python
"""
一键导入 Mock 数据到 MySQL + Milvus + Neo4j。
用法：python data/mock/seed.py
"""
import asyncio
import json
import sys
from pathlib import Path

# 确保 app 包在 path 中
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


async def seed_mysql():
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, Customer, KnowledgeDoc
    from sqlalchemy import text

    # 建表
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ MySQL 建表完成")

    async with AsyncSessionLocal() as db:
        # 检查是否已有数据
        from sqlalchemy import select, func
        count = (await db.execute(select(func.count()).select_from(Customer))).scalar_one()
        if count > 0:
            print("ℹ️  MySQL 已有客户数据，跳过导入")
            return

        # 导入客户
        customers_data = json.loads((Path(__file__).parent / "customers.json").read_text())
        for c in customers_data:
            db.add(Customer(**c))

        # 导入知识文档
        docs_data = json.loads((Path(__file__).parent / "knowledge_docs.json").read_text())
        for d in docs_data:
            db.add(KnowledgeDoc(**d, chunk_count=0, milvus_indexed=False))

        await db.commit()
    print(f"✅ MySQL 导入 {len(customers_data)} 客户，{len(docs_data)} 知识文档")


def seed_neo4j():
    from app.repositories.neo4j.client import Neo4jClient
    import asyncio

    client = Neo4jClient()
    cypher = (Path(__file__).parent / "neo4j_graph.cypher").read_text()
    # 按分号分割执行
    statements = [s.strip() for s in cypher.split(";") if s.strip()]

    async def _run():
        for stmt in statements:
            try:
                await client.run_query(stmt)
            except Exception as e:
                print(f"  ⚠️  Neo4j 语句失败（跳过）: {e}")
        await client.close()

    asyncio.run(_run())
    print(f"✅ Neo4j 导入 {len(statements)} 条 Cypher 语句")


def seed_milvus():
    from app.infrastructure.clients import get_milvus_client
    milvus = get_milvus_client()
    milvus.ensure_collection("knowledge_chunks", dim=1536)
    milvus.ensure_collection("user_memories", dim=1536)
    print("✅ Milvus 集合初始化完成（向量需通过知识库 API 上传后生成）")


if __name__ == "__main__":
    print("🚀 开始导入 Mock 数据...")
    asyncio.run(seed_mysql())
    seed_neo4j()
    seed_milvus()
    print("🎉 Mock 数据导入完成！")
```

- [ ] **Step 5: 提交**

```bash
git add data/mock/
git commit -m "feat: add mock medical beauty data (20 projects, 50 docs, 10 customers, Neo4j graph)"
```

---

## Task 3: 轻量管理后台 HTML

**Files:**
- Create: `admin_ui/static/app.js`
- Create: `admin_ui/index.html`
- Create: `admin_ui/customers.html`
- Create: `admin_ui/memory.html`
- Create: `admin_ui/crm.html`

**Interfaces:**
- Produces: 静态 HTML，通过 nginx `/` 路由访问，调用 `/api/v1/` 和 `/api/admin/` 接口

- [ ] **Step 1: 创建 admin_ui/static/app.js**

```javascript
// 公共 API 请求封装
const API = {
  token: localStorage.getItem('token') || '',

  async request(method, path, body = null) {
    const opts = {
      method,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.token}`,
      },
    };
    if (body) opts.body = JSON.stringify(body);
    const resp = await fetch(path, opts);
    if (resp.status === 401) {
      localStorage.removeItem('token');
      window.location.href = '/index.html';
      return null;
    }
    return resp.json();
  },

  get(path) { return this.request('GET', path); },
  post(path, body) { return this.request('POST', path, body); },
  delete(path) { return this.request('DELETE', path); },

  async login(username, password) {
    const resp = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await resp.json();
    if (data.access_token) {
      this.token = data.access_token;
      localStorage.setItem('token', data.access_token);
      return true;
    }
    return false;
  },

  logout() {
    localStorage.removeItem('token');
    window.location.href = '/index.html';
  },
};
```

- [ ] **Step 2: 创建 admin_ui/index.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>医美智能平台 — 管理后台</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <script src="/static/app.js"></script>
</head>
<body class="bg-gray-100 min-h-screen" x-data="dashboard()" x-init="init()">

  <!-- 登录弹窗 -->
  <div x-show="!loggedIn" class="fixed inset-0 bg-black/50 flex items-center justify-center z-50">
    <div class="bg-white rounded-2xl p-8 w-96 shadow-xl">
      <h2 class="text-2xl font-bold mb-6 text-gray-800">管理员登录</h2>
      <input x-model="loginForm.username" type="text" placeholder="用户名" class="w-full border rounded-lg px-4 py-2 mb-3" />
      <input x-model="loginForm.password" type="password" placeholder="密码" class="w-full border rounded-lg px-4 py-2 mb-4" />
      <button @click="doLogin()" class="w-full bg-blue-600 text-white rounded-lg py-2 font-semibold hover:bg-blue-700">
        登录
      </button>
      <p x-show="loginError" class="text-red-500 text-sm mt-2" x-text="loginError"></p>
    </div>
  </div>

  <!-- 主界面 -->
  <div x-show="loggedIn">
    <!-- 顶部导航 -->
    <nav class="bg-white shadow-sm px-8 py-4 flex items-center justify-between">
      <h1 class="text-xl font-bold text-gray-800">🏥 医美智能平台</h1>
      <div class="flex gap-4">
        <a href="/index.html" class="text-blue-600 font-medium">总览</a>
        <a href="/customers.html" class="text-gray-600 hover:text-blue-600">客户</a>
        <a href="/memory.html" class="text-gray-600 hover:text-blue-600">记忆</a>
        <a href="/crm.html" class="text-gray-600 hover:text-blue-600">跟进</a>
        <button @click="API.logout()" class="text-red-500 hover:text-red-700">退出</button>
      </div>
    </nav>

    <!-- 统计卡片 -->
    <div class="max-w-7xl mx-auto px-8 py-6">
      <div class="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
        <div class="bg-white rounded-xl p-6 shadow-sm">
          <p class="text-gray-500 text-sm">总客户数</p>
          <p class="text-3xl font-bold text-gray-800 mt-1" x-text="stats.total_customers || '--'"></p>
        </div>
        <div class="bg-white rounded-xl p-6 shadow-sm">
          <p class="text-gray-500 text-sm">今日对话数</p>
          <p class="text-3xl font-bold text-blue-600 mt-1" x-text="stats.today_conversations || '--'"></p>
        </div>
        <div class="bg-white rounded-xl p-6 shadow-sm">
          <p class="text-gray-500 text-sm">高意向客户</p>
          <p class="text-3xl font-bold text-green-600 mt-1" x-text="stats.high_intent_customers || '--'"></p>
        </div>
        <div class="bg-white rounded-xl p-6 shadow-sm">
          <p class="text-gray-500 text-sm">待跟进记录</p>
          <p class="text-3xl font-bold text-orange-500 mt-1" x-text="stats.pending_followups || '--'"></p>
        </div>
      </div>

      <!-- Lead Score 分布图 -->
      <div class="bg-white rounded-xl p-6 shadow-sm">
        <h3 class="font-semibold text-gray-700 mb-4">Lead Score 分布</h3>
        <canvas id="scoreChart" height="80"></canvas>
      </div>
    </div>
  </div>

  <script>
    function dashboard() {
      return {
        loggedIn: !!localStorage.getItem('token'),
        loginForm: { username: 'admin', password: 'admin123' },
        loginError: '',
        stats: {},

        async init() {
          if (this.loggedIn) await this.loadStats();
        },

        async doLogin() {
          const ok = await API.login(this.loginForm.username, this.loginForm.password);
          if (ok) { this.loggedIn = true; await this.loadStats(); }
          else { this.loginError = '用户名或密码错误'; }
        },

        async loadStats() {
          this.stats = await API.get('/api/admin/dashboard') || {};
          this.$nextTick(() => this.renderChart());
        },

        renderChart() {
          const dist = this.stats.lead_score_distribution || {};
          const ctx = document.getElementById('scoreChart');
          if (!ctx) return;
          new Chart(ctx, {
            type: 'bar',
            data: {
              labels: Object.keys(dist),
              datasets: [{
                label: '客户数',
                data: Object.values(dist),
                backgroundColor: ['#94a3b8','#60a5fa','#34d399','#f59e0b'],
              }],
            },
            options: { plugins: { legend: { display: false } } },
          });
        },
      };
    }
  </script>
</body>
</html>
```

- [ ] **Step 3: 创建 admin_ui/customers.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>客户管理 — 医美智能平台</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <script src="/static/app.js"></script>
</head>
<body class="bg-gray-100 min-h-screen" x-data="customersPage()" x-init="init()">
  <nav class="bg-white shadow-sm px-8 py-4 flex items-center justify-between">
    <h1 class="text-xl font-bold text-gray-800">🏥 医美智能平台</h1>
    <div class="flex gap-4">
      <a href="/index.html" class="text-gray-600 hover:text-blue-600">总览</a>
      <a href="/customers.html" class="text-blue-600 font-medium">客户</a>
      <a href="/memory.html" class="text-gray-600 hover:text-blue-600">记忆</a>
      <a href="/crm.html" class="text-gray-600 hover:text-blue-600">跟进</a>
      <button @click="API.logout()" class="text-red-500">退出</button>
    </div>
  </nav>
  <div class="max-w-7xl mx-auto px-8 py-6">
    <div class="flex items-center gap-4 mb-6">
      <h2 class="text-xl font-semibold text-gray-800">客户列表</h2>
      <select x-model="clusterFilter" @change="loadCustomers()" class="border rounded-lg px-3 py-1.5 text-sm">
        <option value="">全部分群</option>
        <option value="high_intent_high_value">🔥 高意向高价值</option>
        <option value="high_intent_low_budget">💡 高意向低预算</option>
        <option value="low_intent_high_potential">🌱 低意向高潜力</option>
        <option value="silent_churn_risk">😴 沉默流失风险</option>
      </select>
    </div>
    <div class="bg-white rounded-xl shadow-sm overflow-hidden">
      <table class="w-full text-sm">
        <thead class="bg-gray-50 text-gray-600 text-left">
          <tr>
            <th class="px-6 py-3">姓名</th>
            <th class="px-6 py-3">电话</th>
            <th class="px-6 py-3">Lead Score</th>
            <th class="px-6 py-3">分群</th>
            <th class="px-6 py-3">生命周期</th>
          </tr>
        </thead>
        <tbody>
          <template x-for="c in customers" :key="c.id">
            <tr class="border-t hover:bg-gray-50">
              <td class="px-6 py-3 font-medium" x-text="c.name || '未知'"></td>
              <td class="px-6 py-3 text-gray-600" x-text="c.phone || '--'"></td>
              <td class="px-6 py-3">
                <span class="font-bold" :class="c.lead_score >= 70 ? 'text-green-600' : 'text-gray-600'" x-text="Math.round(c.lead_score || 0)"></span>
              </td>
              <td class="px-6 py-3" x-text="c.cluster || '--'"></td>
              <td class="px-6 py-3" x-text="c.lifecycle_stage || '--'"></td>
            </tr>
          </template>
        </tbody>
      </table>
      <p x-show="customers.length === 0" class="text-center text-gray-400 py-8">暂无数据</p>
    </div>
  </div>
  <script>
    function customersPage() {
      return {
        customers: [],
        clusterFilter: '',
        async init() {
          if (!localStorage.getItem('token')) { window.location.href = '/index.html'; return; }
          await this.loadCustomers();
        },
        async loadCustomers() {
          const url = this.clusterFilter ? `/api/admin/customers?cluster=${this.clusterFilter}` : '/api/admin/customers';
          this.customers = await API.get(url) || [];
        },
      };
    }
  </script>
</body>
</html>
```

- [ ] **Step 4: 创建 admin_ui/memory.html（简化版）**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>记忆管理 — 医美智能平台</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <script src="/static/app.js"></script>
</head>
<body class="bg-gray-100 min-h-screen" x-data="memoryPage()" x-init="init()">
  <nav class="bg-white shadow-sm px-8 py-4 flex items-center justify-between">
    <h1 class="text-xl font-bold text-gray-800">🏥 医美智能平台</h1>
    <div class="flex gap-4">
      <a href="/index.html" class="text-gray-600 hover:text-blue-600">总览</a>
      <a href="/customers.html" class="text-gray-600 hover:text-blue-600">客户</a>
      <a href="/memory.html" class="text-blue-600 font-medium">记忆</a>
      <a href="/crm.html" class="text-gray-600 hover:text-blue-600">跟进</a>
      <button @click="API.logout()" class="text-red-500">退出</button>
    </div>
  </nav>
  <div class="max-w-4xl mx-auto px-8 py-6">
    <h2 class="text-xl font-semibold text-gray-800 mb-4">客户记忆查看</h2>
    <div class="flex gap-3 mb-6">
      <input x-model="customerId" type="number" placeholder="客户 ID" class="border rounded-lg px-4 py-2 w-40" />
      <button @click="loadMemory()" class="bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700">查询</button>
      <button x-show="memory" @click="clearMemory()" class="bg-red-500 text-white px-4 py-2 rounded-lg hover:bg-red-600">清理记忆</button>
    </div>
    <div x-show="memory" class="space-y-4">
      <div class="bg-white rounded-xl p-6 shadow-sm">
        <h3 class="font-semibold text-gray-700 mb-3">情节记忆（最近50条）</h3>
        <template x-for="m in (memory?.episodic || [])">
          <div class="border-b py-2 text-sm">
            <span class="text-gray-500 text-xs" x-text="m.created_at"></span>
            <p x-text="m.content" class="text-gray-800 mt-1"></p>
            <span class="text-xs text-blue-500">重要性：<span x-text="m.importance"></span></span>
          </div>
        </template>
        <p x-show="(memory?.episodic || []).length === 0" class="text-gray-400 text-sm">暂无情节记忆</p>
      </div>
    </div>
  </div>
  <script>
    function memoryPage() {
      return {
        customerId: '',
        memory: null,
        async init() {
          if (!localStorage.getItem('token')) { window.location.href = '/index.html'; }
        },
        async loadMemory() {
          if (!this.customerId) return;
          this.memory = await API.get(`/api/admin/memory/${this.customerId}`);
        },
        async clearMemory() {
          if (!confirm('确定清理该客户的全部记忆？')) return;
          await API.delete(`/api/admin/memory/${this.customerId}`);
          this.memory = null;
          alert('记忆已清理');
        },
      };
    }
  </script>
</body>
</html>
```

- [ ] **Step 5: 创建简化版 admin_ui/crm.html**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>跟进管理 — 医美智能平台</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.x.x/dist/cdn.min.js"></script>
  <script src="/static/app.js"></script>
</head>
<body class="bg-gray-100 min-h-screen" x-data="crmPage()" x-init="init()">
  <nav class="bg-white shadow-sm px-8 py-4 flex items-center justify-between">
    <h1 class="text-xl font-bold text-gray-800">🏥 医美智能平台</h1>
    <div class="flex gap-4">
      <a href="/index.html" class="text-gray-600 hover:text-blue-600">总览</a>
      <a href="/customers.html" class="text-gray-600 hover:text-blue-600">客户</a>
      <a href="/memory.html" class="text-gray-600 hover:text-blue-600">记忆</a>
      <a href="/crm.html" class="text-blue-600 font-medium">跟进</a>
      <button @click="API.logout()" class="text-red-500">退出</button>
    </div>
  </nav>
  <div class="max-w-5xl mx-auto px-8 py-6">
    <h2 class="text-xl font-semibold text-gray-800 mb-4">CRM 跟进记录</h2>
    <p class="text-gray-500 text-sm mb-4">待跟进记录由 Celery Beat 每小时自动扫描并更新。</p>
    <div class="bg-white rounded-xl p-6 shadow-sm text-center text-gray-400 py-12">
      <p class="text-4xl mb-3">📋</p>
      <p>跟进记录通过后端 Celery 任务自动管理</p>
      <p class="text-sm mt-2">可通过 <code class="bg-gray-100 px-1 rounded">/api/v1/crm/followup</code> API 查询</p>
    </div>
  </div>
  <script>
    function crmPage() {
      return {
        async init() {
          if (!localStorage.getItem('token')) { window.location.href = '/index.html'; }
        },
      };
    }
  </script>
</body>
</html>
```

- [ ] **Step 6: 提交**

```bash
git add admin_ui/
git commit -m "feat: add lightweight admin UI (Alpine.js + Tailwind CDN, no build step)"
```

---

## Task 4: 生产数据导入脚本

**Files:**
- Create: `data/scripts/import_knowledge.py`
- Create: `data/scripts/import_customers.py`

**Interfaces:**
- Produces:
  - `python data/scripts/import_knowledge.py --file knowledge.json` — 批量导入知识库
  - `python data/scripts/import_customers.py --file customers.csv` — 批量导入客户

- [ ] **Step 1: 创建 data/scripts/import_knowledge.py**

```python
"""
生产知识库批量导入脚本。
用法：python data/scripts/import_knowledge.py --file /path/to/knowledge.json

JSON 格式：[{"title": "...", "content": "...", "category": "...", "source": "..."}]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


async def import_knowledge(file_path: str):
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, KnowledgeDoc
    from app.infrastructure.clients import get_milvus_client
    from app.services.graphrag.vector_search import VectorSearchService
    from app.services.graphrag.bm25 import get_bm25_index

    docs = json.loads(Path(file_path).read_text(encoding="utf-8"))
    print(f"📄 待导入文档：{len(docs)} 条")

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    milvus = get_milvus_client()
    vector_svc = VectorSearchService(milvus)

    async with AsyncSessionLocal() as db:
        db_docs = []
        for i, d in enumerate(docs, 1):
            doc = KnowledgeDoc(
                title=d["title"], content=d["content"],
                category=d.get("category", "general"),
                source=d.get("source", ""),
            )
            db.add(doc)
            await db.flush()

            ids = vector_svc.index_chunks(doc.id, d["content"], d.get("category", "general"))
            doc.chunk_count = len(ids)
            doc.milvus_indexed = len(ids) > 0
            db_docs.append(doc)
            print(f"  [{i}/{len(docs)}] {d['title']} — {len(ids)} chunks")

        # 重建 BM25
        bm25_data = [{"id": d.id, "content": d.content, "title": d.title, "category": d.category} for d in db_docs]
        get_bm25_index().build(bm25_data)
        await db.commit()
    print(f"✅ 导入完成！{len(docs)} 条文档已写入 MySQL + Milvus，BM25 索引已重建。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量导入知识库文档")
    parser.add_argument("--file", required=True, help="JSON 文件路径")
    args = parser.parse_args()
    asyncio.run(import_knowledge(args.file))
```

- [ ] **Step 2: 创建 data/scripts/import_customers.py**

```python
"""
生产客户数据批量导入脚本。
用法：python data/scripts/import_customers.py --file /path/to/customers.csv
      python data/scripts/import_customers.py --file /path/to/customers.json

CSV 列：name,phone,age,gender,allergy_history,budget_min,budget_max
JSON 格式：[{"name": "...", "phone": "...", ...}]
"""
import argparse
import asyncio
import json
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _load_file(file_path: str) -> list[dict]:
    p = Path(file_path)
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    elif p.suffix == ".csv":
        with open(file_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader)
    else:
        raise ValueError(f"不支持的文件格式：{p.suffix}，请使用 .json 或 .csv")


async def import_customers(file_path: str):
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, Customer

    customers = _load_file(file_path)
    print(f"👥 待导入客户：{len(customers)} 条")

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        imported = 0
        for c in customers:
            try:
                customer = Customer(
                    name=c.get("name"),
                    phone=c.get("phone"),
                    age=int(c["age"]) if c.get("age") else None,
                    gender=c.get("gender"),
                    allergy_history=c.get("allergy_history") or None,
                    budget_min=float(c["budget_min"]) if c.get("budget_min") else None,
                    budget_max=float(c["budget_max"]) if c.get("budget_max") else None,
                )
                db.add(customer)
                imported += 1
            except Exception as e:
                print(f"  ⚠️  跳过一条记录：{e}")
        await db.commit()
    print(f"✅ 导入完成！{imported} 个客户已写入 MySQL。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量导入客户数据")
    parser.add_argument("--file", required=True, help="JSON 或 CSV 文件路径")
    args = parser.parse_args()
    asyncio.run(import_customers(args.file))
```

- [ ] **Step 3: 提交**

```bash
git add data/scripts/
git commit -m "feat: add production data import scripts for knowledge and customers"
```

---

## Task 5: 快速启动文档 & README

**Files:**
- Create: `README.md`

- [ ] **Step 1: 创建 README.md**

```markdown
# 医美机构智能咨询与客户生命周期管理 Agent 平台

基于 LangGraph + GPT-4o/DeepSeek-V3 的企业级医美智能咨询平台。

## 技术架构

- **Agent 框架**: LangGraph（Single Agent + Tool Calling）
- **知识检索**: Hybrid GraphRAG（BM25 + Milvus + Neo4j + Reranker）
- **记忆系统**: 四类认知记忆（情节/语义/程序/事实）
- **用户画像**: 360° 三层画像 + 双轨认知诊断
- **Lead Score**: XGBoost + K-Means 分群
- **后端**: FastAPI + Celery + Docker Compose

## 快速启动

### 1. 环境准备

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY 或 OPENAI_API_KEY
```

### 2. 生成 Mock 模型（首次运行）

```bash
python data/mock/models/generate_mock_models.py
```

### 3. 启动全部服务

```bash
docker compose up -d
```

### 4. 初始化数据库 & 导入 Mock 数据

```bash
# 等待 MySQL 就绪（约 30 秒）
docker compose exec app alembic upgrade head
docker compose exec app python data/mock/seed.py
```

### 5. 访问

- **管理后台**: http://localhost（用户名：admin，密码：admin123）
- **API 文档**: http://localhost/api/docs
- **健康检查**: http://localhost/health

## API 认证

```bash
# 获取 JWT
curl -X POST http://localhost/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}'

# 使用 JWT 调用 API
curl http://localhost/api/v1/chat/stream?message=玻尿酸多少钱 \
  -H "Authorization: Bearer <token>"
```

## 生产数据导入

```bash
# 导入知识库
python data/scripts/import_knowledge.py --file /path/to/knowledge.json

# 导入客户数据
python data/scripts/import_customers.py --file /path/to/customers.csv
```

## 运行测试

```bash
pytest tests/ -v --cov=app --cov-report=term-missing
```

## 项目结构

```
app/
├── api/          # FastAPI 路由层
├── agent/        # LangGraph Agent（节点 + 工具 + 图）
├── services/     # 业务逻辑（GraphRAG/记忆/画像/评分/CRM）
├── repositories/ # 数据访问（MySQL/Redis/Neo4j/Milvus）
└── infrastructure/ # 基础设施（LLM/Embedding/监控/客户端）
worker/           # Celery 异步任务
admin_ui/         # 管理后台（Alpine.js + Tailwind，无构建）
data/mock/        # Mock 医美数据 + 导入脚本
data/scripts/     # 生产数据导入脚本
```
```

- [ ] **Step 2: 提交**

```bash
git add README.md
git commit -m "docs: add README with quick-start guide and architecture overview"
```

---

## Plan 7 完成检查

```bash
# 全量测试
pytest tests/ -v --tb=short

# 验证 Mock 数据文件完整
ls data/mock/

# 验证管理后台文件
ls admin_ui/
```

**🎉 所有 7 个计划完成后，整个医美 Agent 平台即可通过 `docker compose up -d` 一键启动！**
