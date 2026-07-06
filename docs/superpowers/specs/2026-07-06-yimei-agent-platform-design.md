# 医美机构智能咨询与客户生命周期管理 Agent 平台 — 设计文档

**日期：** 2026-07-06  
**状态：** 已批准，待实现  
**技术栈：** LangGraph · FastAPI · Neo4j · Milvus · Redis · MySQL · Celery · Docker · XGBoost · K-Means

---

## 1. 项目概述

基于 LangGraph + GPT-4o/DeepSeek-V3 构建的企业级医美机构智能咨询与客户生命周期管理平台。采用 **Single Agent + Tool Calling** 架构，融合以下核心能力：

- **Hybrid GraphRAG**：BM25 + Milvus 向量检索 + Rerank + Neo4j 多跳推理
- **四类认知记忆**：情节、语义、程序、事实记忆，分落不同存储引擎
- **用户 360° 画像**：基础画像 + 推断画像 + 演化时间线
- **Memory Reflection 三级推理**：L1 规则 / L2 小模型 / L3 大模型门控
- **双轨认知诊断**：Inferred Profile（长期稳定）+ Memory Reflection（短期动态）
- **Lead Score**：XGBoost 评分 + K-Means 客户分群
- **CRM 自动跟进**：Celery 异步调度，全生命周期管理

### 关键决策

| 决策项 | 选择 | 理由 |
|--------|------|------|
| LLM | GPT-4o + DeepSeek-V3，`config.yaml` 切换 | 灵活适配成本与能力需求 |
| 部署方式 | 全 Docker Compose 自托管 | 开箱即用，无云服务依赖 |
| 架构模式 | 模块化单体（非微服务） | 运维简单，LangGraph 零网络延迟 |
| 认证 | JWT（8h） + API Key | 前端 + 第三方系统双通道 |
| 前端 | FastAPI 后端 + 轻量管理后台（Alpine.js） | 无构建步骤，快速交付 |
| 数据 | Mock 数据内置 + 生产导入脚本 | 快速启动验证兼顾真实部署 |

---

## 2. 整体架构

### 分层模型

```
┌──────────────────────────────────────────┐
│            nginx（80/443）                │
│     反向代理 + 静态管理后台文件            │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│         FastAPI App（:8000）              │
│  api/v1/  ·  api/admin/  ·  /health      │
│  JWT + API Key 中间件                     │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│          LangGraph Agent                 │
│  intent → memory_load → retrieval →      │
│  reasoning → generate → profile_update  │
└──┬───────────────────────────────────────┘
   │ Tool Calling
   ├─ search_tool     → GraphRAG Services
   ├─ recommend_tool  → Profile Services
   ├─ crm_tool        → CRM Services
   └─ score_tool      → Lead Score Services
               │
┌──────────────▼───────────────────────────┐
│            Services 层                   │
│  graphrag/ · memory/ · profile/          │
│  lead_score/ · crm/                      │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│          Repositories 层                 │
│  mysql/ · neo4j/ · milvus/ · redis/      │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│       存储引擎（Docker Compose）           │
│  MySQL · Neo4j · Milvus · Redis          │
└──────────────────────────────────────────┘

Celery Worker/Beat（独立进程）
  ├─ crm_followup：定时跟进任务
  ├─ profile_sync：画像异步更新
  └─ score_batch：批量评分 + 模型再训练
```

### 项目目录结构

```
yimei/
├── docker-compose.yml
├── docker-compose.dev.yml
├── .env.example
├── pyproject.toml
├── alembic/
│
├── app/
│   ├── main.py
│   ├── config.py                   # Pydantic Settings，模型切换在此
│   ├── api/
│   │   ├── v1/
│   │   │   ├── chat.py             # SSE 流式对话
│   │   │   ├── customers.py
│   │   │   ├── crm.py
│   │   │   ├── knowledge.py
│   │   │   └── auth.py
│   │   └── admin/
│   │       ├── dashboard.py
│   │       ├── lead_score.py
│   │       └── memory.py
│   ├── agent/
│   │   ├── graph.py
│   │   ├── state.py                # AgentState TypedDict
│   │   ├── nodes/
│   │   │   ├── intent.py
│   │   │   ├── retrieval.py
│   │   │   ├── memory_load.py
│   │   │   ├── reasoning.py
│   │   │   ├── generate.py
│   │   │   └── profile_update.py
│   │   └── tools/
│   │       ├── search_tool.py
│   │       ├── recommend_tool.py
│   │       ├── crm_tool.py
│   │       └── score_tool.py
│   ├── services/
│   │   ├── graphrag/
│   │   │   ├── bm25.py
│   │   │   ├── vector_search.py
│   │   │   ├── reranker.py
│   │   │   └── graph_traversal.py
│   │   ├── memory/
│   │   │   ├── episodic.py
│   │   │   ├── semantic.py
│   │   │   ├── procedural.py
│   │   │   ├── factual.py
│   │   │   └── manager.py
│   │   ├── profile/
│   │   │   ├── base_profile.py
│   │   │   ├── inferred_profile.py
│   │   │   └── timeline.py
│   │   ├── lead_score/
│   │   │   ├── model.py
│   │   │   └── trainer.py
│   │   └── crm/
│   │       ├── tracker.py
│   │       └── scheduler.py
│   ├── repositories/
│   │   ├── mysql/
│   │   ├── neo4j/
│   │   ├── milvus/
│   │   └── redis/
│   └── infrastructure/
│       ├── llm.py                  # LLM 工厂（GPT-4o / DeepSeek-V3）
│       ├── embeddings.py
│       └── monitoring.py
│
├── worker/
│   ├── celery_app.py
│   └── tasks/
│       ├── crm_followup.py
│       ├── profile_sync.py
│       └── score_batch.py
│
├── admin_ui/
│   ├── index.html
│   ├── customers.html
│   ├── memory.html
│   ├── crm.html
│   └── static/
│
├── data/
│   ├── mock/
│   └── scripts/
│
└── tests/
    ├── unit/
    ├── integration/
    └── e2e/
```

---

## 3. LangGraph Agent 核心工作流

### AgentState

```python
class AgentState(TypedDict):
    session_id: str
    user_id: str
    messages: list[BaseMessage]
    intent: str                    # consultation / recommendation / booking / complaint
    memory_context: MemoryContext
    profile: UserProfile
    retrieval_results: list[Document]
    reflection_level: int          # 1 / 2 / 3
    reflection_output: dict
    crm_context: dict
    stream_tokens: list[str]
```

### 节点执行顺序与条件边

```
START
  │
  ▼
intent_node          → 意图分类（规则 + LLM fallback）
  │
  ▼
memory_load_node     → 并行加载四类记忆 + 画像
  │
  ▼
retrieval_node       → Hybrid GraphRAG
  │ (intent == "complex") ──► graph_traversal（Neo4j 多跳）
  │ (else) ─────────────────► 跳过 Neo4j
  ▼
reasoning_node       → Memory Reflection 三级门控
  │
  ▼
generate_node        → SSE 流式生成 + Tool Calling
  │
  ▼
profile_update_node  → 发 Celery 任务（非阻塞）
  │
END
```

**容错设计：** 每个节点 `try/except`，失败时写 warning 日志并以空结果继续，不中断对话。

---

## 4. Hybrid GraphRAG

### 检索流程

```
查询文本
  ├──► BM25（rank_bm25）       召回 Top-20
  ├──► Milvus 向量检索          召回 Top-20
  └──► Neo4j 多跳（条件触发）   返回子图路径
          │
          ▼
     CrossEncoder Reranker（ms-marco-MiniLM-L-6-v2）
          │
          ▼
     Top-5 context → generate_node
```

### Neo4j 知识图谱 Schema

```cypher
(:Project {name, category, price_min, price_max, recovery_days, description})
  -[:HAS_EFFECT]->       (:Effect {name, severity})
  -[:CONTRAINDICATED_BY]->(:Condition {name})
  -[:ALTERNATIVE_TO]->   (:Project)
  -[:SUITABLE_FOR]->     (:UserProfile {age_range, skin_type})

(:KnowledgeDoc {id, title, category, source})
  -[:MENTIONS]->         (:Project)
  -[:RELATES_TO]->       (:Condition)
```

### Milvus Collections

| Collection | 维度 | Scalar Fields | 用途 |
|------------|------|---------------|------|
| `knowledge_chunks` | 1536 | doc_id, category, source | 知识库文档块 |
| `user_memories` | 1536 | user_id, memory_type, importance | 用户长期语义记忆 |

- chunk_size=512 token，overlap=50 token
- BM25 索引：应用启动时从 MySQL 加载，Celery 任务异步重建

---

## 5. 四类认知记忆模型

### 存储映射

| 记忆类型 | 内容 | 存储 | TTL |
|----------|------|------|-----|
| 情节记忆（Episodic） | 具体对话事件 | MySQL `episodic_memories` | 90 天 |
| 语义记忆（Semantic） | 抽象知识/偏好 | Milvus `user_memories` | 重要性衰减 |
| 程序记忆（Procedural） | 行为模式/习惯 | Redis Hash + 计数器 | 永久（定期裁剪） |
| 事实记忆（Factual） | 姓名/年龄/过敏史 | MySQL `customers` | 永久 |

### MemoryManager 四大机制

1. **重要性评分**：关键词权重（本地，零成本）+ LLM 打分（L2 触发，0-1 分），低于 0.3 不写入
2. **压缩归纳**：情节记忆超 50 条时，Celery 调用 LLM 摘要压缩→写入语义记忆
3. **冲突消解**：事实记忆写入检测矛盾（如年龄），保留最新值并记录变更历史
4. **动态遗忘**：情节记忆 TTL 90 天，语义记忆按重要性 + 最后访问时间裁剪

### 读取策略（memory_load_node）

- 近 10 条情节记忆（MySQL，按时间倒序）
- Top-5 语义记忆（Milvus ANN，按当前查询向量）
- 全量程序记忆（Redis，体积小）
- 全量事实记忆（MySQL customers 表）
- 合并为 `MemoryContext` 注入 AgentState

---

## 6. 用户画像引擎 + 双轨认知诊断

### 三层画像结构

```
Layer 1 基础画像（显式）
  姓名、年龄、联系方式、过敏史、手术记录、预算范围
  存储：MySQL customers 表标准列

Layer 2 推断画像 Inferred Profile（低频更新）
  决策风格、风险敏感度、价格敏感度、兴趣品类、信任模式
  存储：MySQL customers.inferred_profile（JSON列）
  更新：XGBoost 特征 + L3 推理产出，每周或重大行为触发

Layer 3 演化时间线（append-only）
  存储：MySQL profile_timeline 表
  每次重大推断变更记录 diff + 触发原因 + 时间戳
```

### 双轨解耦

| 轨道 | 更新频率 | 存储 | 消费方 |
|------|----------|------|--------|
| Inferred Profile | 低（周/重大行为） | MySQL | recommend_tool 个性化权重 |
| Memory Reflection | 每次对话后（Celery） | Redis（TTL 7天） | reasoning_node + CRM 策略 |

### Memory Reflection 三级门控

```python
# reasoning_node
if L1_rules_match(state):
    # 规则引擎：~70% 场景覆盖，零 LLM 成本
    return apply_L1_rules(state)

elif is_key_action(state):
    # L2：询价、比较竞品、犹豫词等关键行为
    result = small_model_detect(state)   # 配置项 small_model（默认 deepseek-chat）
    redis.setex(f"reflection:{user_id}", 604800, result)

elif (
    state.profile.lead_score >= 70
    and len(state.messages) >= 6          # 3轮对话
    and redis.incr(f"l3_count:{today}") <= L3_DAILY_LIMIT
):
    # L3：高价值用户 + 复杂障碍，深度推理
    result = large_model_reason(state)   # GPT-4o / DeepSeek-V3
    update_inferred_profile(result)
    redis.setex(f"reflection:{user_id}", 604800, result)
```

---

## 7. Lead Score + CRM 自动跟进

### XGBoost 特征集

| 特征类别 | 具体特征 |
|----------|---------|
| 行为特征 | 对话次数、询价频率、浏览项目数、停留时长 |
| 意图特征 | 预约意向词频、比较竞品次数、犹豫信号次数 |
| 画像特征 | 预算范围分段、年龄段、历史成交金额 |
| 时序特征 | 最近活跃天数、沉默周期、节假日活跃度 |

### K-Means 四群分类

| 群体 | 特征 | CRM 策略 |
|------|------|---------|
| 🔥 高意向高价值 | Score≥70，高预算 | 立即人工跟进 |
| 💡 高意向低预算 | Score≥70，低预算 | 推荐分期/入门项目 |
| 🌱 低意向高潜力 | Score<70，高活跃 | 内容培育 |
| 😴 沉默流失风险 | 低分+长期不活跃 | 唤醒活动 |

### CRM 表结构（MySQL）

```sql
customers            -- 客户主数据，含 inferred_profile JSON列
conversations        -- 对话记录（session_id, messages JSON）
episodic_memories    -- 情节记忆（user_id, content, importance, expires_at）
profile_timeline     -- 画像演化（user_id, diff JSON, trigger, created_at）
crm_followups        -- 跟进记录（customer_id, action, script, status, scheduled_at）
lead_score_history   -- 分数历史（customer_id, score, cluster, features JSON）
knowledge_docs       -- 知识库文档
model_versions       -- XGBoost 模型版本（支持回滚）
llm_call_logs        -- LLM 调用日志（模型名、token 用量、延迟、节点名）
```

### Celery 任务

| 任务 | 触发方式 | 频率 |
|------|---------|------|
| `crm_followup` | Beat 定时 + 事件触发 | 每小时扫描 |
| `profile_sync` | 对话结束后异步 | 实时 |
| `score_batch` | Beat 定时 | 每天凌晨 |
| `model_retrain` | Beat 定时 | 每周 |
| `memory_compress` | 情节记忆超限触发 | 按需 |
| `bm25_rebuild` | 知识库变更触发 | 按需 |

---

## 8. API 设计

### 核心接口

```
POST   /api/v1/auth/login          JWT 登录
POST   /api/v1/auth/refresh        刷新 Token

GET    /api/v1/chat/stream         SSE 流式对话（Bearer JWT，?session_id=xxx&message=xxx）
POST   /api/v1/chat/session        新建会话
DELETE /api/v1/chat/session/{id}   清除会话

GET    /api/v1/customers           客户列表（分页+筛选）
GET    /api/v1/customers/{id}      客户详情 + 画像
PATCH  /api/v1/customers/{id}      更新基础画像

POST   /api/v1/knowledge/upload    上传知识文档（触发 Milvus 写入 + BM25 重建）
GET    /api/v1/knowledge           知识库列表

POST   /api/v1/crm/followup        记录跟进结果（X-API-Key）
GET    /api/v1/score/{customer_id} 获取 Lead Score（X-API-Key）

GET    /api/admin/dashboard        看板数据
GET    /api/admin/customers        管理侧客户列表（含分群）
GET    /api/admin/memory/{uid}     查看用户记忆
DELETE /api/admin/memory/{uid}     清理用户记忆

GET    /health                     健康检查（含各依赖连通状态）
GET    /metrics                    Prometheus 指标
```

---

## 9. 基础设施

### Docker Compose 服务

| 服务 | 镜像 | 端口 | 持久化 |
|------|------|------|--------|
| `app` | 自构建 | 8000 | - |
| `worker` | 自构建（同 app） | - | - |
| `beat` | 自构建（同 app） | - | - |
| `mysql` | mysql:8.0 | 3306 | volume: mysql_data |
| `redis` | redis:7-alpine | 6379 | volume: redis_data |
| `neo4j` | neo4j:5 | 7474/7687 | volume: neo4j_data |
| `milvus` | milvus/milvus:v2.4.0 | 19530 | volume: milvus_data |
| `nginx` | nginx:alpine | 80 | - |

### LLM 工厂（infrastructure/llm.py）

```python
# config.yaml 中配置
llm:
  provider: deepseek          # deepseek | openai
  model: deepseek-chat        # deepseek-chat | gpt-4o
  small_model: deepseek-chat  # L2 推理用小模型（可单独配置）

# 代码中统一使用
llm = LLMFactory.create()     # 返回 LangChain BaseChatModel
```

### 可观测性

- **结构化日志**：`structlog`，JSON 格式，每条含 `trace_id / user_id / session_id / node_name`
- **Metrics**：`prometheus-fastapi-instrumentator` 暴露 `/metrics`，含 LLM 调用次数、token 用量、延迟分位数
- **健康检查**：`/health` 并行检查 MySQL / Redis / Neo4j / Milvus 连通性
- **LLM 追踪**：每次调用记录模型名、输入/输出 token、延迟、节点名到 MySQL `llm_call_logs`

---

## 10. 错误处理策略

| 场景 | 处理方式 |
|------|---------|
| LLM 调用超时/失败 | 指数退避重试 3 次，失败降级为规则回答 |
| Milvus 检索失败 | 跳过向量检索，仅用 BM25 结果 |
| Neo4j 超时 | 跳过图遍历，记录 warning |
| 记忆写入失败 | 异步重试队列，不影响当前对话 |
| Celery 任务失败 | 自动重试 3 次，死信队列记录 |
| 认证失败 | 统一 401/403 响应，不泄露内部信息 |

---

## 11. 测试策略

| 层次 | 范围 | 工具 |
|------|------|------|
| 单元测试 | 各 Service / Repository 方法 | pytest + pytest-asyncio |
| 集成测试 | API 接口端到端（含真实 DB） | pytest + httpx + testcontainers |
| Agent 测试 | LangGraph 节点输入输出 | pytest + LangGraph 测试工具 |
| E2E 测试 | 完整对话流程 | pytest + Docker Compose test profile |

Mock 数据内置于 `data/mock/`，测试环境自动加载。

---

## 12. 数据与启动

### Mock 数据（快速启动）
`data/mock/` 包含：
- 20 个医美项目（含 Neo4j 图关系）
- 50 条知识库文档（含 Milvus 向量）
- 10 个示例客户（含画像和对话历史）
- 预训练的 XGBoost 模型 pickle

### 生产数据导入脚本（`data/scripts/`）
- `import_knowledge.py`：CSV/JSON → MySQL + Milvus + BM25 + Neo4j
- `import_customers.py`：CRM 系统历史数据 → MySQL
- `train_model.py`：基于真实数据重新训练 XGBoost + K-Means

### 快速启动

```bash
cp .env.example .env          # 填写 API Key
docker compose up -d          # 启动全部服务（含自动建表和 Mock 数据导入）
open http://localhost          # 管理后台
curl http://localhost/health   # 健康检查
```
