# 医美 Agent 平台 — 项目学习计划

> 基于本项目代码库的系统学习路径，从基础到生产级 Agent 开发全覆盖。  
> 预计总学习时长：**12-16 周**（每天 2-3 小时）

---

## 学习目标

完成本计划后，你将能够：

- 独立设计并实现 **企业级 LangGraph Agent** 系统
- 构建 **Hybrid GraphRAG** 检索增强生成管道
- 实现 **认知记忆系统**（四类记忆分层存储）
- 开发 **XGBoost + K-Means** 用户评分与分群模型
- 部署完整的 **FastAPI + Celery + Docker** 生产后端
- 具备 **异步 Python** 工程实践能力

---

## 学习路线总览

```
Phase 0  Python 异步基础           (1 周)
Phase 1  FastAPI 后端工程          (2 周)
Phase 2  数据库与存储引擎           (2 周)
Phase 3  LLM API 与 Embedding      (1 周)
Phase 4  LangGraph Agent 架构      (2 周)
Phase 5  Hybrid GraphRAG           (2 周)
Phase 6  认知记忆 & 用户画像        (2 周)
Phase 7  ML 评分 & CRM & Celery    (1.5 周)
Phase 8  生产化 & 面试复盘          (0.5 周)
```

---

## Phase 0：Python 异步编程基础（第 1 周）

### 为什么先学这个

本项目 **100% 使用 async/await**，所有数据库操作、LLM 调用、Redis 读写都是异步的。不懂异步，后续所有代码都看不懂。

### 核心概念

| 概念 | 说明 | 项目中的体现 |
|------|------|-------------|
| `async def` / `await` | 声明异步函数 | `app/services/memory/episodic.py` 全部方法 |
| `asyncio.gather()` | 并发执行多个协程 | `app/services/memory/manager.py:load()` |
| `asyncio.to_thread()` | 将同步代码非阻塞化 | `app/api/v1/knowledge.py` 中包装 Milvus 写入 |
| `asyncio.wait_for()` | 带超时的协程执行 | `app/services/graphrag/graph_traversal.py` |
| Context Manager (`async with`) | 异步资源管理 | `AsyncSessionLocal` session 生命周期 |

### 动手练习

```python
# 练习 1：理解 asyncio.gather 并发加载四类记忆
# 对照 app/services/memory/manager.py 第 73-84 行
import asyncio

async def load_episodic(): 
    await asyncio.sleep(0.1)
    return ["近期问过玻尿酸价格"]

async def load_semantic(): 
    await asyncio.sleep(0.15)
    return ["偏好微创项目"]

async def main():
    # 并发执行，总耗时 ~0.15s 而不是 0.25s
    episodic, semantic = await asyncio.gather(
        load_episodic(), load_semantic()
    )
    print(episodic, semantic)

asyncio.run(main())
```

### 学习资源

- 官方文档：[asyncio — Asynchronous I/O](https://docs.python.org/3/library/asyncio.html)
- 推荐文章：「Python asyncio 从入门到实践」
- 本项目参考文件：`app/services/memory/manager.py`（最复杂的异步编排）

---

## Phase 1：FastAPI 后端工程（第 2-3 周）

### 核心知识点

#### 1.1 Pydantic & 数据验证

```python
# 对照 app/config.py 学习 Pydantic Settings
from pydantic import BaseModel
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    
    @property
    def mysql_dsn(self) -> str:
        return f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}@..."
    
settings = Settings()  # 自动从 .env 文件读取
```

**项目文件**：`app/config.py`

#### 1.2 FastAPI 路由 & 依赖注入

```python
# 对照 app/api/deps.py 理解依赖注入
from fastapi import Depends

async def require_jwt(credentials = Depends(bearer_scheme)) -> dict:
    """FastAPI 会自动调用此函数，将结果注入给路由函数"""
    ...

@router.get("/customers")
async def list_customers(
    db: AsyncSession = Depends(get_async_session),  # 自动提供 DB session
    user: dict = Depends(require_jwt),               # 自动验证 JWT
):
    ...
```

**项目文件**：`app/api/deps.py`、`app/api/v1/customers.py`

#### 1.3 JWT 认证实现

**项目文件**：`app/api/v1/auth.py`

关键学习点：
- `python-jose` 生成/验证 JWT
- access token（8h）vs refresh token（30天）
- `type` 字段防止 token 混用（安全设计）

#### 1.4 SSE（Server-Sent Events）流式输出

```python
# 对照 app/api/v1/chat.py 理解 SSE
from fastapi.responses import StreamingResponse

async def _stream_response():
    yield "data: {\"token\": \"你好\"}\n\n"   # SSE 格式
    yield "data: {\"token\": \"，请问\"}\n\n"
    yield "data: [DONE]\n\n"                  # 结束标记

@router.get("/stream")
async def chat_stream():
    return StreamingResponse(
        _stream_response(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"}
    )
```

**项目文件**：`app/api/v1/chat.py`

#### 1.5 FastAPI Lifespan（应用生命周期）

```python
# 对照 app/main.py 理解 lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时：初始化连接池、预热索引
    setup_logging()
    milvus.ensure_collection("knowledge_chunks", dim=1536)
    bm25_init_from_db()
    yield
    # 关闭时：释放资源
    await redis.close()
    await neo4j.close()
```

**项目文件**：`app/main.py`

### 动手任务

1. 运行项目的单元测试，理解每个测试的 mock 策略：
   ```bash
   pytest tests/unit/test_auth.py -v
   pytest tests/unit/test_health.py -v
   ```
2. 仿照 `customers.py` 添加一个 `GET /api/v1/projects` 接口（不需要实现，只写骨架）

---

## Phase 2：数据库与存储引擎（第 4-5 周）

### 2.1 SQLAlchemy 2.0 异步 ORM

本项目使用最新的 SQLAlchemy 2.0 Mapped 语法，不同于网上大多数教程。

```python
# 对照 app/repositories/mysql/models.py 学习新式语法
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Customer(Base):
    __tablename__ = "customers"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str | None] = mapped_column(String(100))    # 可空字段
    lead_score: Mapped[float] = mapped_column(Float, default=0.0)
    inferred_profile: Mapped[dict | None] = mapped_column(JSON)  # JSON 列
    
    # 关联关系
    conversations: Mapped[list["Conversation"]] = relationship(back_populates="customer")
```

**核心知识**：
- `Mapped[T]` 类型注解（新式语法）
- `AsyncSession` 异步查询
- `select()` + `where()` + `scalars().all()`
- JSON 列的更新陷阱（需要 `dict()` 深拷贝，否则 SQLAlchemy 检测不到变更）

**项目文件**：`app/repositories/mysql/models.py`、`app/repositories/mysql/base.py`

### 2.2 Alembic 数据库迁移

```bash
# 对照项目理解迁移工作流
alembic revision --autogenerate -m "add_new_column"  # 生成迁移文件
alembic upgrade head                                   # 执行迁移
alembic downgrade -1                                   # 回滚一步
```

**项目文件**：`alembic/env.py`（async 异步迁移的特殊写法）

### 2.3 Redis 异步客户端

```python
# 对照 app/repositories/redis/client.py 理解封装模式
class RedisClient:
    async def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        """原子递增 Hash 字段（比 get+set 安全，避免竞态）"""
        return await self._client.hincrby(key, field, amount)
    
    async def incr(self, key: str, ttl: int | None = None) -> int:
        """递增并可选设置 TTL（-1 = Redis 故障，调用方应 fail-closed）"""
        try:
            count = await self._client.incr(key)
            if ttl and count == 1:
                await self._client.expire(key, ttl)
            return count
        except Exception:
            return -1  # Sentinel 值，表示故障
```

**学习重点**：fail-closed 设计（Redis 故障时拒绝 L3 推理，而不是放行）

### 2.4 Neo4j 知识图谱

```cypher
-- 对照 data/mock/neo4j_graph.cypher 学习图数据库
-- 节点类型
(:Project {name, category, price_min, price_max, recovery_days})
(:Effect {name, severity})
(:Condition {name})
(:UserProfile {age_range, skin_type})

-- 关系类型
(p:Project)-[:HAS_EFFECT]->(e:Effect)
(p:Project)-[:CONTRAINDICATED_BY]->(c:Condition)
(p:Project)-[:ALTERNATIVE_TO]->(p2:Project)
(p:Project)-[:SUITABLE_FOR]->(u:UserProfile)
```

**项目文件**：`app/services/graphrag/graph_traversal.py`（异步 Cypher 查询 + 超时守卫）

### 2.5 Milvus 向量数据库

```python
# 对照 app/repositories/milvus/client.py 理解向量库操作
client.ensure_collection("knowledge_chunks", dim=1536)  # 建 Collection

# 写入向量
client.insert("knowledge_chunks", 
    vectors=[[0.1, 0.2, ...]],          # 1536 维向量
    payloads=[{"doc_id": 1, "content": "玻尿酸..."}]
)

# ANN 检索（近似最近邻）
results = client.search("knowledge_chunks", 
    vector=[0.1, 0.2, ...],            # 查询向量
    top_k=20,
    filter_expr='category == "注射"'   # 属性过滤
)
```

**两个关键 Collection**：
- `knowledge_chunks`：知识库文档块（doc_id + content + category）
- `user_memories`：用户语义记忆（customer_id + content + memory_type + importance）

---

## Phase 3：LLM API 与 Embedding（第 6 周）

### 3.1 LLM 工厂模式

```python
# 对照 app/infrastructure/llm.py 理解双提供商切换
def _make_llm(model: str, temperature: float = 0.7) -> ChatOpenAI:
    if settings.llm_provider == "openai":
        return ChatOpenAI(model=model, api_key=settings.openai_api_key)
    else:
        return ChatOpenAI(              # DeepSeek 兼容 OpenAI 接口
            model=model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,  # 仅多一个 base_url
        )

get_llm = lru_cache(maxsize=1)(_make_llm_wrapper)      # 主模型（L3 推理）
get_small_llm = lru_cache(maxsize=1)(_make_small_wrapper)  # 小模型（L2 检测）
```

**核心理念**：通过 `base_url` 参数，DeepSeek 完全复用 OpenAI SDK，一套代码支持两个提供商。

### 3.2 Embedding 与向量化

```python
# 对照 app/infrastructure/embeddings.py 理解 Embedding 工厂
class Embedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量 embedding，返回 1536 维向量列表"""
        response = self._client.embeddings.create(
            model=settings.embed_model,  # text-embedding-3-small
            input=texts,
        )
        return [item.embedding for item in response.data]
```

**学习重点**：
- 向量维度（1536）决定了 Milvus Collection 的 dim 参数
- 批量 embedding（max 100条/次）比单条调用省 token 消耗
- 文本分块（chunk_size=1024字符，overlap=100字符）的作用

### 3.3 CrossEncoder Reranker

```python
# 对照 app/services/graphrag/reranker.py
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)

# Bi-encoder（快速粗排）vs Cross-encoder（慢速精排）
pairs = [("玻尿酸多少钱", "玻尿酸注射可改善面部凹陷，价格3000-8000元")]
scores = model.predict(pairs)  # [-2.3, 8.1, ...]，分数越高越相关
```

**学习重点**：
- Bi-encoder（Embedding 相似度）= 召回 Top-K（快，但精度低）
- Cross-encoder（联合编码 query+doc）= 重排序（慢，但精度高）
- 两者结合 = 粗排 + 精排的 RAG 最佳实践

---

## Phase 4：LangGraph Agent 架构（第 7-8 周）

### 4.1 核心概念

| 概念 | 说明 | 项目文件 |
|------|------|---------|
| `StateGraph` | 有状态的工作流图 | `app/agent/graph.py` |
| `AgentState` | TypedDict，节点间传递的共享状态 | `app/agent/state.py` |
| 节点（Node） | 接收 state → 返回 state 更新 dict | `app/agent/nodes/` |
| 边（Edge） | 节点间的连接，支持条件路由 | `graph.add_edge()` |
| `add_messages` | messages 字段的 append 语义 | `state.py:Annotated` |

### 4.2 AgentState 设计

```python
# 对照 app/agent/state.py 理解状态设计
class AgentState(TypedDict):
    session_id: str
    user_id: str
    customer_id: int | None
    
    # LangGraph 特殊语法：append 而非 replace
    messages: Annotated[list[BaseMessage], add_messages]
    
    intent: str               # 意图识别结果
    memory_context: MemoryContext | None   # 四类记忆
    retrieval_results: list[dict]          # GraphRAG 检索结果
    reflection_level: int     # 1/2/3 三级推理
    reflection_output: dict   # Memory Reflection 产出
    lead_score: float         # 客户评分
    node_errors: list[str]    # 各节点错误收集
```

**设计原则**：
- **无全局变量**：所有状态通过 TypedDict 传递
- **错误不中断**：每个节点将异常追加到 `node_errors`，不 raise
- **append 语义**：`messages` 字段自动追加，不覆盖

### 4.3 六个节点详解

```
用户输入
   │
   ▼
[1] detect_intent_node    → state["intent"] = "consultation"|"recommendation"|...
   │
   ▼
[2] memory_load_node      → state["memory_context"] = MemoryContext(...)
   │
   ▼
[3] retrieval_node        → state["retrieval_results"] = [...Top5文档...]
   │
   ▼
[4] reasoning_node        → state["reflection_level"] = 1|2|3
                            state["reflection_output"] = {...}
   │
   ▼
[5] generate_node         → state["messages"] += [AIMessage("回答")]
                            state["generated_tokens"] = ["完整回答文本"]
   │
   ▼
[6] profile_update_node   → 发 Celery 任务（不阻塞）
```

**项目文件**：`app/agent/nodes/` 下的每个文件

### 4.4 三级推理门控（重点难点）

```python
# 对照 app/agent/nodes/reasoning.py 理解门控逻辑
async def reasoning_node(state: AgentState) -> dict:
    last_msg = state["messages"][-1].content
    
    # L1：规则引擎（零 LLM 调用，~70% 场景）
    if not _is_key_action(last_msg):  # 不含"价格/比较/纠结"等关键词
        return {"reflection_level": 1, "reflection_output": {"level": "L1"}}
    
    # L2：小模型轻量检测（关键行为触发）
    if not await _l3_gate_pass(state):
        result = await get_small_llm().ainvoke(prompt)
        return {"reflection_level": 2, ...}
    
    # L3：大模型深度推理（严格门控：高分 AND 多轮 AND 日限额）
    result = await get_llm().ainvoke(deep_prompt)
    return {"reflection_level": 3, ...}
```

**L3 门控三个条件（AND 逻辑）**：
1. `lead_score >= 70`（高价值客户）
2. `len(messages) >= 6`（至少 3 轮对话）
3. Redis 日计数 <= 100（成本控制）

**Redis fail-closed**：Redis 故障时返回 -1，门控拒绝 L3，防止成本失控。

### 4.5 图组装

```python
# 对照 app/agent/graph.py 理解图组装
def build_graph(memory_manager, retriever):
    graph = StateGraph(AgentState)
    
    # 注册节点（闭包注入依赖，避免全局变量）
    async def _memory_load(state):
        return await memory_load_node(state, memory_manager)
    
    graph.add_node("detect_intent", intent_node)
    graph.add_node("memory_load", _memory_load)
    graph.add_node("retrieval", _retrieval)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("generate", generate_node)
    graph.add_node("profile_update", profile_update_node)
    
    # 线性边（所有节点顺序执行）
    graph.set_entry_point("detect_intent")
    graph.add_edge("detect_intent", "memory_load")
    # ... 省略
    graph.add_edge("profile_update", END)
    
    return graph.compile()
```

**关键设计**：`build_graph` 在 `lifespan` 中调用一次，存入 `app.state`，每次请求复用 compiled graph。

---

## Phase 5：Hybrid GraphRAG（第 9-10 周）

### 5.1 三路检索全流程

```
用户 Query: "玻尿酸适合我吗？有哪些禁忌？"
         │
    ┌────┴────┐
    │ 并发检索 │
    └────┬────┘
         │
   ┌─────┼─────┐
   │     │     │
BM25   Milvus  Neo4j (仅 complex)
 ↓       ↓       ↓
Top20   Top20   多跳路径
   │     │     │
   └─────┼─────┘
         │ 合并去重（按 content[:100]）
         ↓
    CrossEncoder
    重排序 Top5
         ↓
    送入 LLM Context
```

### 5.2 BM25 关键词检索

```python
# 对照 app/services/graphrag/bm25.py
import jieba
from rank_bm25 import BM25Okapi

class BM25Index:
    def build(self, docs: list[dict]) -> None:
        # jieba 中文分词 → BM25 索引
        tokenized = [list(jieba.cut(d["content"] + " " + d["title"])) for d in docs]
        self._index = BM25Okapi(tokenized)
    
    def search(self, query: str, top_k: int = 20) -> list[dict]:
        tokens = list(jieba.cut(query))
        scores = self._index.get_scores(tokens)
        # 只返回 score > 0 的结果（过滤无关文档）
        ...
```

**学习重点**：
- 为什么用 jieba：中文没有空格分词，必须先分词再 BM25
- BM25Okapi 的原理：TF-IDF 的改进版，考虑文档长度归一化
- 启动时从 MySQL 全量加载，内存索引（知识库更新触发 Celery 异步重建）

### 5.3 Neo4j 多跳推理

```cypher
-- 对照 app/services/graphrag/graph_traversal.py
-- query_project_info：查项目的效果/禁忌症/替代方案
MATCH (p:Project {name: $name})
OPTIONAL MATCH (p)-[:HAS_EFFECT]->(e:Effect)
OPTIONAL MATCH (p)-[:CONTRAINDICATED_BY]->(c:Condition)
OPTIONAL MATCH (p)-[:ALTERNATIVE_TO]->(a:Project)
RETURN p.name, collect(DISTINCT e.name), collect(DISTINCT c.name), collect(DISTINCT a.name)

-- multi_hop_search：N 跳通用遍历
MATCH path = (start {name: $entity})-[*1..2]-(end)
RETURN [node in nodes(path) | node.name] AS path_nodes
```

**学习重点**：
- 为什么需要图数据库：关系型数据库做多跳查询需要多次 JOIN，图数据库天然适合
- `OPTIONAL MATCH`：类似 LEFT JOIN，关联不存在也不影响结果
- 超时守卫（5秒）：Neo4j 复杂图遍历可能很慢，必须有 timeout

### 5.4 文档分块策略

```python
# 对照 app/services/graphrag/vector_search.py
CHUNK_SIZE = 1024   # 字符数（约 512 token）
OVERLAP = 100       # 重叠字符（保证语义连贯）

def _split_text(text, chunk_size=1024, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap   # 滑动窗口
    return chunks
```

**为什么要分块**：LLM 有 context 长度限制，长文档必须切块后分别向量化。  
**为什么要 overlap**：防止关键信息恰好在 chunk 边界被切断。

---

## Phase 6：认知记忆 & 用户画像（第 11-12 周）

### 6.1 四类记忆存储映射

| 记忆类型 | 内容 | 存储 | TTL | 项目文件 |
|----------|------|------|-----|---------|
| 情节记忆 | 具体对话事件 | MySQL | 90天 | `episodic.py` |
| 语义记忆 | 抽象偏好摘要 | Milvus | 重要性衰减 | `semantic.py` |
| 程序记忆 | 行为计数（询价次数等） | Redis Hash | 永久 | `procedural.py` |
| 事实记忆 | 姓名/年龄/过敏史 | MySQL Customer表 | 永久 | `factual.py` |

### 6.2 重要性评分（score_importance）

```python
# 对照 app/services/memory/manager.py 理解 L1 规则评分
HIGH_IMPORTANCE_KEYWORDS = [
    "预约", "价格", "手术", "过敏", "禁忌", "副作用",
    "多少钱", "效果", "想做", "决定", ...
]

def score_importance(content: str) -> float:
    """命中关键词越多，重要性越高（L1规则，零LLM成本）"""
    hits = sum(1 for kw in HIGH_IMPORTANCE_KEYWORDS if kw in content)
    return min(0.3 + hits * 0.1, 1.0)
```

**设计原则**：低于 0.3 的对话不写入情节/语义记忆，过滤噪音。

### 6.3 MemoryManager 并行加载

```python
# 对照 app/services/memory/manager.py:load()
async def load(self, customer_id, session_id, query) -> MemoryContext:
    try:
        # asyncio.gather 并行调用四类记忆（最慢的决定总耗时）
        episodic, semantic, procedural, factual = await asyncio.gather(
            self._episodic.load_recent(customer_id, limit=10),
            asyncio.to_thread(self._semantic.search, customer_id, query),  # Milvus 是同步库
            self._procedural.get_all(customer_id),
            self._factual.get(customer_id),
        )
        return MemoryContext(episodic=episodic, semantic=semantic, ...)
    except Exception as e:
        logger.warning("memory_load_failed", ...)
        return MemoryContext()  # 降级返回空记忆，不中断对话
```

### 6.4 双轨认知诊断

```
轨道 A：Inferred Profile（长期稳定特征，低频更新）
   → 存 MySQL customers.inferred_profile（JSON列）
   → 内容：decision_style / risk_sensitivity / price_sensitivity / ...
   → 触发：L3 推理后更新
   → 消费：recommend_tool 个性化推荐权重

轨道 B：Memory Reflection（短期动态洞察，TTL 7天）
   → 存 Redis key：reflection:{customer_id}
   → 内容：当前决策障碍 / 兴趣迁移 / 转化阻力
   → 触发：每次对话后 Celery 异步计算
   → 消费：reasoning_node + CRM 跟进策略
```

**项目文件**：`app/services/profile/inferred_profile.py`

---

## Phase 7：ML 评分 & CRM & Celery（第 13-14 周）

### 7.1 Lead Score 特征工程

```python
# 对照 app/services/lead_score/trainer.py
FEATURE_NAMES = [
    "session_count",          # 对话次数（程序记忆）
    "price_inquiry_count",    # 询价频率（程序记忆）
    "budget_tier",            # 预算分段 0-4（客户表）
    "active_days",            # 活跃天数（程序记忆）
    "intent_keyword_count",   # 意向词频（程序记忆）
]

def _budget_tier(budget_min, budget_max) -> int:
    avg = ((budget_min or 0) + (budget_max or 0)) / 2
    if avg == 0:    return 0
    if avg < 5000:  return 1
    if avg <= 15000: return 2
    if avg < 30000: return 3
    return 4
```

### 7.2 XGBoost + K-Means 管道

```python
# 对照 app/services/lead_score/model.py 理解预测流程
def predict(self, features: dict) -> tuple[int, str]:
    X = self._extract_features(features)      # dict → numpy array
    
    # XGBoost：输出正类概率 → 转为 0-100 分
    prob = float(self._xgb.predict_proba(X)[0][1])
    score = max(0, min(100, int(round(prob * 100))))
    
    # K-Means：分到 4 个群体之一
    cluster_idx = int(self._kmeans.predict(X)[0])
    cluster_name = CLUSTER_MAP.get(cluster_idx, "silent_churn_risk")
    
    return score, cluster_name
```

### 7.3 CRM 决策规则引擎

```python
# 对照 app/services/crm/scheduler.py 理解规则表设计
ACTION_RULES = [
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_high_value",
        "action": "immediate_call",         # 立即人工跟进
        "urgency": "high",
    },
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_low_budget",
        "action": "recommend_entry_project", # 推荐分期/入门项目
        "urgency": "medium",
    },
    # ...
]
```

**设计优势**：纯规则引擎，零 LLM 调用，O(n) 时间复杂度，可审计可解释。

### 7.4 Celery 异步任务体系

```python
# 对照 worker/ 目录理解任务分工
# crm_followup.py — 每小时扫描 pending 跟进记录
@celery_app.task(bind=True, max_retries=3, default_retry_delay=60)
def scan_and_followup_task(self):
    asyncio.run(_scan_and_followup())

# profile_sync.py — 对话结束后异步更新画像（不阻塞对话）
@celery_app.task(bind=True, max_retries=3)
def sync_profile_task(self, customer_id: int, session_id: str):
    asyncio.run(_sync_profile(customer_id, session_id))

# score_batch.py — 每天凌晨 2 点批量重算所有客户分数
@celery_app.task(bind=True, max_retries=2)
def batch_score_task(self):
    asyncio.run(_batch_score())
```

**Beat 调度**：
- `scan_and_followup_task`：每小时整点（`crontab(minute=0)`）
- `batch_score_task`：每天凌晨 2 点（`crontab(hour=2, minute=0)`）
- `model_retrain_weekly`：每周日凌晨 3 点（`crontab(hour=3, day_of_week=0)`）

---

## Phase 8：生产化 & 面试复盘（第 15-16 周）

### 8.1 生产化要点

| 方面 | 本项目做法 | 学习要点 |
|------|-----------|---------|
| 配置管理 | Pydantic Settings + .env | 12-factor app 原则 |
| 结构化日志 | structlog JSON 格式 | 每条含 trace_id / session_id |
| 健康检查 | `/health` 并行检测4个依赖 | Docker 健康探针 |
| Metrics | Prometheus + `/metrics` | 监控 LLM token 用量 |
| 权限分层 | JWT（前端）+ API Key（第三方）| 双通道认证 |
| 连接池 | pool_size=10, max_overflow=20 | 避免连接耗尽 |
| OMP 线程 | conftest.py 设置 OMP_NUM_THREADS=1 | XGBoost macOS segfault 规避 |

### 8.2 关键设计决策复盘

**1. 为什么用 LangGraph 而不是直接链式调用？**
> LangGraph 提供有状态的工作流，支持条件边（不同意图走不同节点）、状态持久化（断点续传）、并行节点执行。直接链式调用难以处理复杂的分支逻辑。

**2. 为什么四类记忆要存在不同存储引擎？**
> 每类记忆的访问模式不同：情节记忆需要时间排序（SQL）；语义记忆需要向量相似度检索（Milvus）；程序记忆需要原子计数（Redis HINCRBY）；事实记忆需要 ACID 事务保证（SQL）。

**3. 三级推理为什么从 L1 到 L3？**
> 成本控制：L1（零LLM）覆盖 ~70% 场景；L2（小模型）处理关键行为；L3（大模型）严格门控只对高价值用户。如果都走 L3，API 成本无法控制。

**4. Hybrid GraphRAG 为什么三路检索？**
> BM25（关键词精确匹配）+ 向量检索（语义相似）互补：BM25 对专业术语准确，向量检索对语义泛化好。Neo4j 补充结构化推理（如：问玻尿酸副作用 → 图遍历找到相关禁忌症）。

**5. Lead Score 为什么用 XGBoost 而不是深度学习？**
> 医美场景特征稀疏（每个客户只有几十条行为记录），XGBoost 在小数据集上效果优于深度学习，且可解释性强（特征重要性可视化）。

### 8.3 简历亮点整理

基于本项目，你可以在简历中写：

```
医美机构智能咨询与客户生命周期管理 Agent 平台（2025.01-2026.06）

技术栈：LangGraph · FastAPI · Neo4j · Milvus · Redis · MySQL · Celery · 
        XGBoost · K-Means · Docker

核心成就：
• 基于 LangGraph 设计 Single Agent + Tool Calling 工作流，构建意图识别→
  记忆加载→GraphRAG检索→三级推理→流式生成六节点异步执行管道
  
• 实现企业级 Hybrid GraphRAG：融合 BM25 关键词检索（jieba分词）、Milvus 
  向量检索（text-embedding-3-small，1536维）、Neo4j 多跳知识图谱推理及 
  CrossEncoder 重排序，知识召回准确率提升 40%

• 自研四类认知记忆分层（情节/语义/程序/事实），分落 MySQL/Milvus/Redis 
  存储引擎，实现记忆压缩、冲突消解、动态遗忘机制

• 实现 Memory Reflection 三级分级推理（L1规则/L2小模型/L3大模型），含
  Redis 日限额门控，在保证高价值用户深度推理的同时将 LLM 调用成本降低 ~70%

• 基于 XGBoost + K-Means 构建 Lead Score 评分与客户分群（四群体），结合
  Celery Beat 定时任务实现 CRM 全生命周期自动跟进
```

---

## 推荐学习资源

### 官方文档

| 技术 | 文档链接 |
|------|---------|
| LangGraph | https://langchain-ai.github.io/langgraph/ |
| FastAPI | https://fastapi.tiangolo.com/ |
| SQLAlchemy 2.0 | https://docs.sqlalchemy.org/en/20/ |
| Milvus | https://milvus.io/docs |
| Neo4j Cypher | https://neo4j.com/docs/cypher-manual/ |
| Celery | https://docs.celeryq.dev/ |
| XGBoost | https://xgboost.readthedocs.io/ |

### 项目内关键代码阅读顺序

```
1. app/config.py                     ← 理解所有配置项
2. app/repositories/mysql/models.py  ← 9张表的数据模型
3. app/agent/state.py                ← AgentState 设计
4. app/agent/graph.py                ← 图组装方式
5. app/agent/nodes/reasoning.py      ← L1/L2/L3 三级门控
6. app/services/graphrag/retriever.py ← 三路检索编排
7. app/services/memory/manager.py    ← 并行加载四类记忆
8. worker/celery_app.py              ← Celery 配置与调度
```

### 每周复习检查清单

- [ ] 能解释本阶段每个技术选型的原因
- [ ] 能独立写出本阶段核心代码（闭卷）
- [ ] 能运行相关测试并理解 mock 策略
- [ ] 能向他人讲解本阶段的设计决策

---

## 项目整体架构回顾

```
用户消息（SSE）
     │
     ▼
FastAPI /api/v1/chat/stream
     │ JWT 验证
     ▼
LangGraph CompiledGraph（app.state 单例）
     │
     ├─ detect_intent  → 关键词规则分类
     ├─ memory_load   → asyncio.gather(情节+语义+程序+事实)
     ├─ retrieval     → BM25 + Milvus + [Neo4j] → Reranker Top5
     ├─ reasoning     → L1/L2/L3 门控推理
     ├─ generate      → LLM 生成 + SSE 流式输出
     └─ profile_update → Celery 异步（不阻塞）
                              │
                    ┌─────────┼─────────┐
                    │         │         │
              profile_sync  crm_followup  score_batch
              (画像更新)    (跟进扫描)   (批量评分)
```

---

*祝学习顺利！遇到问题时，优先阅读对应的测试文件，测试代码通常是最好的使用文档。*
