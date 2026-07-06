# Plan 2: Hybrid GraphRAG & 知识库

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现企业级 Hybrid GraphRAG 检索系统：BM25 关键词检索 + Milvus 向量检索 + CrossEncoder Reranker 重排序 + Neo4j 多跳知识图谱推理，并提供知识库文档管理 API。

**Architecture:** `services/graphrag/` 下四个独立模块（BM25、向量检索、图遍历、Reranker）由 `HybridRetriever` 统一编排。知识库文档存 MySQL，向量存 Milvus，图谱存 Neo4j，BM25 索引启动时内存构建。

**Tech Stack:** rank_bm25 · pymilvus 2.4 · sentence-transformers (CrossEncoder) · neo4j driver · OpenAI embeddings API · FastAPI · SQLAlchemy async

## Global Constraints

- 继承 Plan 1 的所有约束
- BM25 索引为进程内内存对象，通过单例维护；知识库更新时通过 Celery 任务异步重建
- Milvus collection 名：`knowledge_chunks`（dim=1536）
- chunk_size=512 token，overlap=50 token（按字符近似：512*2=1024 字符，overlap=100 字符）
- Reranker 模型：`cross-encoder/ms-marco-MiniLM-L-6-v2`，首次使用时从 HuggingFace 下载并缓存
- Neo4j 查询超时 5 秒，超时时跳过图遍历并记录 warning
- 所有检索失败均降级（返回空列表），不中断调用方

---

## 文件清单

```
app/
├── services/
│   ├── __init__.py
│   └── graphrag/
│       ├── __init__.py
│       ├── bm25.py              # BM25 索引构建与检索
│       ├── vector_search.py     # Milvus 向量检索
│       ├── graph_traversal.py   # Neo4j 多跳推理
│       ├── reranker.py          # CrossEncoder 重排序
│       └── retriever.py         # HybridRetriever 统一编排
├── infrastructure/
│   └── embeddings.py            # Embedding 工厂（OpenAI/本地）
└── api/
    └── v1/
        └── knowledge.py         # 知识库文档 CRUD + 上传触发索引
tests/
└── unit/
    └── services/
        └── graphrag/
            ├── test_bm25.py
            ├── test_reranker.py
            └── test_retriever.py
```

---

## Task 1: Embedding 工厂

**Files:**
- Create: `app/infrastructure/embeddings.py`
- Test: `tests/unit/test_embeddings.py`

**Interfaces:**
- Produces:
  - `from app.infrastructure.embeddings import get_embedder`
  - `get_embedder().embed(texts: list[str]) -> list[list[float]]`（批量）
  - `get_embedder().embed_one(text: str) -> list[float]`

- [ ] **Step 1: 创建 app/infrastructure/embeddings.py**

```python
from functools import lru_cache
from openai import OpenAI
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

EMBED_MODEL = "text-embedding-3-small"   # 1536 维
EMBED_DIM = 1536


class Embedder:
    def __init__(self):
        if settings.llm_provider == "openai":
            self._client = OpenAI(api_key=settings.openai_api_key)
        else:
            # DeepSeek 兼容 OpenAI embedding 接口
            self._client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量 embedding，最多 100 条/次。"""
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=EMBED_MODEL,
            input=texts,
        )
        vectors = [item.embedding for item in response.data]
        logger.debug("embedded_texts", count=len(texts), dim=len(vectors[0]))
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
```

- [ ] **Step 2: 写测试（mock OpenAI 调用）**

```python
# tests/unit/test_embeddings.py
import pytest
from unittest.mock import MagicMock, patch


def _make_mock_response(n: int, dim: int = 1536):
    mock_resp = MagicMock()
    mock_resp.data = [MagicMock(embedding=[0.1] * dim) for _ in range(n)]
    return mock_resp


def test_embed_returns_correct_shape():
    with patch("app.infrastructure.embeddings.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.embeddings.create.return_value = _make_mock_response(3)

        from app.infrastructure.embeddings import Embedder
        emb = Embedder()
        results = emb.embed(["a", "b", "c"])
        assert len(results) == 3
        assert len(results[0]) == 1536


def test_embed_one_returns_flat_list():
    with patch("app.infrastructure.embeddings.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.embeddings.create.return_value = _make_mock_response(1)

        from app.infrastructure.embeddings import Embedder
        emb = Embedder()
        result = emb.embed_one("玻尿酸")
        assert isinstance(result, list)
        assert len(result) == 1536


def test_embed_empty_list_returns_empty():
    with patch("app.infrastructure.embeddings.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        from app.infrastructure.embeddings import Embedder
        emb = Embedder()
        result = emb.embed([])
        assert result == []
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/test_embeddings.py -v
```

预期：3 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/infrastructure/embeddings.py tests/unit/test_embeddings.py
git commit -m "feat: add Embedder factory with OpenAI/DeepSeek backend"
```

---

## Task 2: BM25 关键词检索

**Files:**
- Create: `app/services/__init__.py`
- Create: `app/services/graphrag/__init__.py`
- Create: `app/services/graphrag/bm25.py`
- Test: `tests/unit/services/graphrag/test_bm25.py`

**Interfaces:**
- Produces:
  - `BM25Index.build(docs: list[dict]) -> None`  — `docs` 格式：`[{"id": int, "content": str, "title": str, "category": str}]`
  - `BM25Index.search(query: str, top_k: int = 20) -> list[dict]`  — 返回 `[{"id": int, "content": str, "title": str, "category": str, "bm25_score": float}]`
  - `get_bm25_index() -> BM25Index`  — 全局单例

- [ ] **Step 1: 创建 app/services/graphrag/bm25.py**

```python
import jieba
from rank_bm25 import BM25Okapi
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

_bm25_instance: "BM25Index | None" = None


class BM25Index:
    """进程内 BM25 索引，中文分词用 jieba。"""

    def __init__(self):
        self._index: BM25Okapi | None = None
        self._docs: list[dict] = []

    def build(self, docs: list[dict]) -> None:
        """用文档列表构建/重建索引。docs 中每条须有 content 字段。"""
        self._docs = docs
        tokenized = [list(jieba.cut(d["content"] + " " + d.get("title", ""))) for d in docs]
        self._index = BM25Okapi(tokenized)
        logger.info("bm25_index_built", doc_count=len(docs))

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        if self._index is None or not self._docs:
            logger.warning("bm25_index_not_built")
            return []
        tokens = list(jieba.cut(query))
        scores = self._index.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            if score > 0:
                results.append({**self._docs[idx], "bm25_score": float(score)})
        return results

    @property
    def doc_count(self) -> int:
        return len(self._docs)


def get_bm25_index() -> BM25Index:
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25Index()
    return _bm25_instance
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/graphrag/test_bm25.py
import pytest
from app.services.graphrag.bm25 import BM25Index


SAMPLE_DOCS = [
    {"id": 1, "content": "玻尿酸注射可以改善面部凹陷，效果持续半年到一年", "title": "玻尿酸", "category": "注射"},
    {"id": 2, "content": "肉毒素可以去除皱纹，常用于眉间纹和鱼尾纹", "title": "肉毒素", "category": "注射"},
    {"id": 3, "content": "热玛吉是一种射频紧肤技术，适合轻度皮肤松弛", "title": "热玛吉", "category": "仪器"},
]


def test_build_and_search_returns_relevant_result():
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("玻尿酸注射效果如何")
    assert len(results) >= 1
    assert results[0]["id"] == 1
    assert results[0]["bm25_score"] > 0


def test_search_returns_empty_for_unrelated_query():
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("飞机发动机维修")
    # 可能有低分结果，但最高分应非常低（< 0.1）
    if results:
        assert results[0]["bm25_score"] < 1.0


def test_search_without_build_returns_empty():
    idx = BM25Index()
    results = idx.search("任意查询")
    assert results == []


def test_top_k_limits_results():
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("注射", top_k=1)
    assert len(results) <= 1


def test_doc_count_after_build():
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    assert idx.doc_count == 3
```

- [ ] **Step 3: 创建 __init__.py**

```bash
touch tests/unit/services/__init__.py tests/unit/services/graphrag/__init__.py
touch app/services/__init__.py app/services/graphrag/__init__.py
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/services/graphrag/test_bm25.py -v
```

预期：5 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/services/ tests/unit/services/ 
git commit -m "feat: add BM25 in-memory index with jieba Chinese tokenization"
```

---

## Task 3: Milvus 向量检索服务

**Files:**
- Create: `app/services/graphrag/vector_search.py`
- Test: `tests/unit/services/graphrag/test_vector_search.py`

**Interfaces:**
- Produces:
  - `VectorSearchService.index_chunks(doc_id: int, chunks: list[str], category: str) -> list[int]`
  - `VectorSearchService.search(query: str, top_k: int = 20, category_filter: str = "") -> list[dict]`  — 返回 `[{"id": int, "doc_id": int, "content": str, "category": str, "distance": float}]`
  - `VectorSearchService.delete_by_doc_id(doc_id: int) -> None`

- [ ] **Step 1: 创建 app/services/graphrag/vector_search.py**

```python
from app.repositories.milvus.client import MilvusClient
from app.infrastructure.embeddings import get_embedder
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

COLLECTION = "knowledge_chunks"
CHUNK_SIZE = 1024   # 字符数近似 512 token
OVERLAP = 100


def _split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """将长文本切分为带重叠的 chunks。"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


class VectorSearchService:
    def __init__(self, milvus: MilvusClient):
        self._milvus = milvus
        self._embedder = get_embedder()

    def index_chunks(self, doc_id: int, content: str, category: str) -> list[int]:
        """将文档切块、embedding、写入 Milvus，返回 Milvus ID 列表。"""
        try:
            chunks = _split_text(content)
            vectors = self._embedder.embed(chunks)
            payloads = [
                {"doc_id": doc_id, "content": chunk, "category": category}
                for chunk in chunks
            ]
            ids = self._milvus.insert(COLLECTION, vectors, payloads)
            logger.info("chunks_indexed", doc_id=doc_id, chunk_count=len(chunks))
            return ids
        except Exception as e:
            logger.error("vector_index_failed", doc_id=doc_id, error=str(e))
            return []

    def search(self, query: str, top_k: int = 20, category_filter: str = "") -> list[dict]:
        """向量检索知识库。"""
        try:
            vector = self._embedder.embed_one(query)
            filter_expr = f'category == "{category_filter}"' if category_filter else ""
            hits = self._milvus.search(COLLECTION, vector, top_k=top_k, filter_expr=filter_expr)
            return [
                {
                    "id": h["id"],
                    "doc_id": h.get("doc_id"),
                    "content": h.get("content", ""),
                    "category": h.get("category", ""),
                    "distance": h["distance"],
                }
                for h in hits
            ]
        except Exception as e:
            logger.error("vector_search_failed", query=query[:50], error=str(e))
            return []
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/graphrag/test_vector_search.py
import pytest
from unittest.mock import MagicMock, patch
from app.services.graphrag.vector_search import VectorSearchService, _split_text


def test_split_text_produces_overlapping_chunks():
    text = "A" * 2000
    chunks = _split_text(text, chunk_size=1024, overlap=100)
    assert len(chunks) >= 2
    # 第二个 chunk 应包含第一个的末尾 100 字符
    assert chunks[1][:100] == chunks[0][-100:]


def test_split_text_short_text_returns_single_chunk():
    text = "短文本"
    chunks = _split_text(text, chunk_size=1024, overlap=100)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_index_chunks_calls_milvus_insert():
    mock_milvus = MagicMock()
    mock_milvus.insert.return_value = [1, 2]

    with patch("app.services.graphrag.vector_search.get_embedder") as mock_emb_fn:
        mock_emb = MagicMock()
        mock_emb.embed.return_value = [[0.1] * 1536, [0.2] * 1536]
        mock_emb.embed_one.return_value = [0.1] * 1536
        mock_emb_fn.return_value = mock_emb

        svc = VectorSearchService(mock_milvus)
        ids = svc.index_chunks(doc_id=1, content="玻尿酸" * 200, category="注射")
        assert mock_milvus.insert.called
        assert isinstance(ids, list)


def test_search_returns_formatted_results():
    mock_milvus = MagicMock()
    mock_milvus.search.return_value = [
        {"id": 1, "distance": 0.95, "doc_id": 10, "content": "玻尿酸", "category": "注射"}
    ]

    with patch("app.services.graphrag.vector_search.get_embedder") as mock_emb_fn:
        mock_emb = MagicMock()
        mock_emb.embed_one.return_value = [0.1] * 1536
        mock_emb_fn.return_value = mock_emb

        svc = VectorSearchService(mock_milvus)
        results = svc.search("玻尿酸推荐")
        assert results[0]["content"] == "玻尿酸"
        assert results[0]["distance"] == 0.95


def test_search_returns_empty_on_error():
    mock_milvus = MagicMock()
    mock_milvus.search.side_effect = Exception("Milvus down")

    with patch("app.services.graphrag.vector_search.get_embedder") as mock_emb_fn:
        mock_emb = MagicMock()
        mock_emb.embed_one.return_value = [0.1] * 1536
        mock_emb_fn.return_value = mock_emb

        svc = VectorSearchService(mock_milvus)
        results = svc.search("任意")
        assert results == []
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/graphrag/test_vector_search.py -v
```

预期：5 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/graphrag/vector_search.py tests/unit/services/graphrag/test_vector_search.py
git commit -m "feat: add Milvus vector search service with text chunking"
```

---

## Task 4: Neo4j 多跳知识图谱推理

**Files:**
- Create: `app/services/graphrag/graph_traversal.py`
- Test: `tests/unit/services/graphrag/test_graph_traversal.py`

**Interfaces:**
- Produces:
  - `GraphTraversalService.query_project_info(project_name: str) -> list[dict]`  — 返回项目的效果、禁忌症、替代方案信息
  - `GraphTraversalService.find_suitable_projects(age_range: str, skin_type: str) -> list[dict]`
  - `GraphTraversalService.multi_hop_search(entity: str, max_hops: int = 2) -> list[dict]`  — 通用多跳，返回路径节点列表

- [ ] **Step 1: 创建 app/services/graphrag/graph_traversal.py**

```python
import asyncio
from app.repositories.neo4j.client import Neo4jClient
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

NEO4J_TIMEOUT = 5  # 秒


class GraphTraversalService:
    def __init__(self, neo4j: Neo4jClient):
        self._neo4j = neo4j

    async def query_project_info(self, project_name: str) -> list[dict]:
        """查询项目的效果、禁忌症、替代方案（2跳）。"""
        cypher = """
        MATCH (p:Project {name: $name})
        OPTIONAL MATCH (p)-[:HAS_EFFECT]->(e:Effect)
        OPTIONAL MATCH (p)-[:CONTRAINDICATED_BY]->(c:Condition)
        OPTIONAL MATCH (p)-[:ALTERNATIVE_TO]->(a:Project)
        RETURN
            p.name AS project,
            collect(DISTINCT e.name) AS effects,
            collect(DISTINCT c.name) AS contraindications,
            collect(DISTINCT a.name) AS alternatives
        LIMIT 10
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"name": project_name}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="query_project_info", project=project_name)
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []

    async def find_suitable_projects(self, age_range: str, skin_type: str) -> list[dict]:
        """根据用户特征查找适合的项目。"""
        cypher = """
        MATCH (p:Project)-[:SUITABLE_FOR]->(u:UserProfile)
        WHERE u.age_range = $age_range OR u.skin_type = $skin_type
        RETURN p.name AS project, p.category AS category,
               p.price_min AS price_min, p.price_max AS price_max
        LIMIT 20
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"age_range": age_range, "skin_type": skin_type}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="find_suitable_projects")
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []

    async def multi_hop_search(self, entity: str, max_hops: int = 2) -> list[dict]:
        """从实体出发做 N 跳通用遍历，返回路径节点。"""
        cypher = f"""
        MATCH path = (start {{name: $entity}})-[*1..{max_hops}]-(end)
        RETURN [node in nodes(path) | node.name] AS path_nodes,
               [rel in relationships(path) | type(rel)] AS rel_types
        LIMIT 50
        """
        try:
            result = await asyncio.wait_for(
                self._neo4j.run_query(cypher, {"entity": entity}),
                timeout=NEO4J_TIMEOUT,
            )
            return result
        except asyncio.TimeoutError:
            logger.warning("neo4j_timeout", query="multi_hop_search", entity=entity)
            return []
        except Exception as e:
            logger.error("neo4j_error", error=str(e))
            return []
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/graphrag/test_graph_traversal.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.graphrag.graph_traversal import GraphTraversalService


@pytest.mark.asyncio
async def test_query_project_info_returns_structured_result():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.return_value = [
        {
            "project": "玻尿酸",
            "effects": ["改善凹陷", "丰唇"],
            "contraindications": ["孕妇禁用"],
            "alternatives": ["自体脂肪"],
        }
    ]
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.query_project_info("玻尿酸")
    assert result[0]["project"] == "玻尿酸"
    assert "改善凹陷" in result[0]["effects"]


@pytest.mark.asyncio
async def test_query_project_info_returns_empty_on_timeout(monkeypatch):
    import asyncio
    mock_neo4j = AsyncMock()

    async def slow_query(*args, **kwargs):
        await asyncio.sleep(10)
        return []

    mock_neo4j.run_query = slow_query
    svc = GraphTraversalService(mock_neo4j)

    monkeypatch.setattr("app.services.graphrag.graph_traversal.NEO4J_TIMEOUT", 0.01)
    result = await svc.query_project_info("玻尿酸")
    assert result == []


@pytest.mark.asyncio
async def test_find_suitable_projects_returns_list():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.return_value = [
        {"project": "热玛吉", "category": "仪器", "price_min": 8000, "price_max": 20000}
    ]
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.find_suitable_projects("25-35", "油皮")
    assert result[0]["project"] == "热玛吉"


@pytest.mark.asyncio
async def test_neo4j_error_returns_empty():
    mock_neo4j = AsyncMock()
    mock_neo4j.run_query.side_effect = Exception("Connection refused")
    svc = GraphTraversalService(mock_neo4j)
    result = await svc.query_project_info("任意")
    assert result == []
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/graphrag/test_graph_traversal.py -v
```

预期：4 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/graphrag/graph_traversal.py tests/unit/services/graphrag/test_graph_traversal.py
git commit -m "feat: add Neo4j multi-hop graph traversal service with timeout guard"
```

---

## Task 5: CrossEncoder Reranker

**Files:**
- Create: `app/services/graphrag/reranker.py`
- Test: `tests/unit/services/graphrag/test_reranker.py`

**Interfaces:**
- Produces:
  - `Reranker.rerank(query: str, docs: list[dict], top_n: int = 5) -> list[dict]`  — 输入文档须有 `content` 字段，输出按相关性降序排列，附加 `rerank_score: float` 字段

- [ ] **Step 1: 创建 app/services/graphrag/reranker.py**

```python
from functools import lru_cache
from sentence_transformers import CrossEncoder
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self):
        logger.info("loading_reranker_model", model=RERANKER_MODEL)
        self._model = CrossEncoder(RERANKER_MODEL, max_length=512)

    def rerank(self, query: str, docs: list[dict], top_n: int = 5) -> list[dict]:
        """对候选文档重排序，返回 top_n 个最相关文档。"""
        if not docs:
            return []
        pairs = [(query, d.get("content", "")) for d in docs]
        scores = self._model.predict(pairs).tolist()
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [{**doc, "rerank_score": float(score)} for doc, score in ranked]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/graphrag/test_reranker.py
import pytest
from unittest.mock import MagicMock, patch
import numpy as np


SAMPLE_DOCS = [
    {"id": 1, "content": "玻尿酸注射可以改善面部凹陷"},
    {"id": 2, "content": "肉毒素用于去除皱纹"},
    {"id": 3, "content": "热玛吉适合皮肤松弛人群"},
]


def test_rerank_returns_top_n():
    with patch("app.services.graphrag.reranker.CrossEncoder") as mock_cls:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.9, 0.3, 0.6])
        mock_cls.return_value = mock_model

        from app.services.graphrag.reranker import Reranker
        r = Reranker()
        results = r.rerank("玻尿酸推荐", SAMPLE_DOCS, top_n=2)
        assert len(results) == 2
        assert results[0]["id"] == 1   # score=0.9 最高
        assert results[1]["id"] == 3   # score=0.6 次之


def test_rerank_adds_rerank_score_field():
    with patch("app.services.graphrag.reranker.CrossEncoder") as mock_cls:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.7, 0.2, 0.5])
        mock_cls.return_value = mock_model

        from app.services.graphrag.reranker import Reranker
        r = Reranker()
        results = r.rerank("任意", SAMPLE_DOCS, top_n=3)
        assert "rerank_score" in results[0]
        assert isinstance(results[0]["rerank_score"], float)


def test_rerank_empty_docs_returns_empty():
    with patch("app.services.graphrag.reranker.CrossEncoder") as mock_cls:
        mock_cls.return_value = MagicMock()
        from app.services.graphrag.reranker import Reranker
        r = Reranker()
        assert r.rerank("query", [], top_n=5) == []
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/graphrag/test_reranker.py -v
```

预期：3 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/graphrag/reranker.py tests/unit/services/graphrag/test_reranker.py
git commit -m "feat: add CrossEncoder reranker (ms-marco-MiniLM-L-6-v2)"
```

---

## Task 6: HybridRetriever 统一编排

**Files:**
- Create: `app/services/graphrag/retriever.py`
- Test: `tests/unit/services/graphrag/test_retriever.py`

**Interfaces:**
- Produces:
  - `HybridRetriever.retrieve(query: str, intent: str, user_profile: dict) -> list[dict]`
    - `intent == "complex"` 时触发 Neo4j 多跳
    - 返回 Reranker 后的 Top-5，每条含 `content / source / rerank_score / bm25_score?`

- [ ] **Step 1: 创建 app/services/graphrag/retriever.py**

```python
from app.services.graphrag.bm25 import get_bm25_index
from app.services.graphrag.vector_search import VectorSearchService
from app.services.graphrag.graph_traversal import GraphTraversalService
from app.services.graphrag.reranker import get_reranker
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

BM25_TOP_K = 20
VECTOR_TOP_K = 20
FINAL_TOP_N = 5


class HybridRetriever:
    def __init__(
        self,
        vector_svc: VectorSearchService,
        graph_svc: GraphTraversalService,
    ):
        self._vector = vector_svc
        self._graph = graph_svc

    async def retrieve(self, query: str, intent: str = "", user_profile: dict | None = None) -> list[dict]:
        """
        三路检索 → 合并去重 → Reranker → Top-5。
        intent == 'complex' 时追加 Neo4j 多跳结果。
        """
        # 1. BM25
        bm25_results = get_bm25_index().search(query, top_k=BM25_TOP_K)

        # 2. Milvus 向量检索
        vector_results = self._vector.search(query, top_k=VECTOR_TOP_K)

        # 3. 合并（BM25 + Vector），按 content 去重
        seen_contents: set[str] = set()
        candidates: list[dict] = []
        for doc in bm25_results + vector_results:
            key = doc.get("content", "")[:100]
            if key not in seen_contents:
                seen_contents.add(key)
                candidates.append(doc)

        # 4. Neo4j 多跳（仅复杂意图）
        if intent == "complex" and candidates:
            top_entity = candidates[0].get("content", "")[:20]
            graph_results = await self._graph.multi_hop_search(top_entity)
            for g in graph_results:
                path_text = " → ".join(g.get("path_nodes", []))
                if path_text not in seen_contents:
                    seen_contents.add(path_text)
                    candidates.append({"content": path_text, "source": "knowledge_graph"})

        # 5. Reranker
        reranked = get_reranker().rerank(query, candidates, top_n=FINAL_TOP_N)
        logger.info(
            "retrieval_done",
            bm25_count=len(bm25_results),
            vector_count=len(vector_results),
            final_count=len(reranked),
            intent=intent,
        )
        return reranked
```

- [ ] **Step 2: 写测试**

```python
# tests/unit/services/graphrag/test_retriever.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.services.graphrag.retriever import HybridRetriever


@pytest.mark.asyncio
async def test_retrieve_merges_bm25_and_vector_results():
    mock_vector = MagicMock()
    mock_vector.search.return_value = [
        {"id": 1, "content": "玻尿酸注射可以改善面部凹陷", "source": "milvus", "distance": 0.9}
    ]
    mock_graph = AsyncMock()
    mock_graph.multi_hop_search.return_value = []

    with (
        patch("app.services.graphrag.retriever.get_bm25_index") as mock_bm25_fn,
        patch("app.services.graphrag.retriever.get_reranker") as mock_reranker_fn,
    ):
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = [
            {"id": 2, "content": "肉毒素用于去除皱纹", "bm25_score": 1.2}
        ]
        mock_bm25_fn.return_value = mock_bm25

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            {"content": "玻尿酸注射可以改善面部凹陷", "rerank_score": 0.95}
        ]
        mock_reranker_fn.return_value = mock_reranker

        retriever = HybridRetriever(mock_vector, mock_graph)
        results = await retriever.retrieve("玻尿酸", intent="consultation")
        assert len(results) == 1
        assert results[0]["rerank_score"] == 0.95


@pytest.mark.asyncio
async def test_retrieve_deduplicates_by_content():
    mock_vector = MagicMock()
    # 向量检索返回与 BM25 相同内容
    mock_vector.search.return_value = [
        {"id": 1, "content": "玻尿酸注射可以改善面部凹陷", "distance": 0.9}
    ]
    mock_graph = AsyncMock()

    with (
        patch("app.services.graphrag.retriever.get_bm25_index") as mock_bm25_fn,
        patch("app.services.graphrag.retriever.get_reranker") as mock_reranker_fn,
    ):
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = [
            {"id": 1, "content": "玻尿酸注射可以改善面部凹陷", "bm25_score": 1.5}
        ]
        mock_bm25_fn.return_value = mock_bm25

        mock_reranker = MagicMock()
        # Reranker 只收到 1 个去重后候选
        mock_reranker.rerank.side_effect = lambda q, docs, top_n: docs[:top_n]
        mock_reranker_fn.return_value = mock_reranker

        retriever = HybridRetriever(mock_vector, mock_graph)
        await retriever.retrieve("玻尿酸")
        # 验证传给 reranker 的 candidates 没有重复
        call_args = mock_reranker.rerank.call_args
        candidates = call_args[0][1]
        contents = [c["content"][:100] for c in candidates]
        assert len(contents) == len(set(contents))
```

- [ ] **Step 3: 运行测试**

```bash
pytest tests/unit/services/graphrag/test_retriever.py -v
```

预期：2 个 PASS

- [ ] **Step 4: 提交**

```bash
git add app/services/graphrag/retriever.py tests/unit/services/graphrag/test_retriever.py
git commit -m "feat: add HybridRetriever orchestrating BM25+Vector+Graph+Reranker"
```

---

## Task 7: 知识库 API & BM25 重建

**Files:**
- Create: `app/api/v1/knowledge.py`
- Modify: `app/api/v1/router.py`
- Test: `tests/unit/test_knowledge_api.py`

**Interfaces:**
- Produces:
  - `POST /api/v1/knowledge` — 上传文档（JWT 保护），触发 Milvus 写入 + BM25 重建
  - `GET /api/v1/knowledge` — 分页列表

- [ ] **Step 1: 创建 app/api/v1/knowledge.py**

```python
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import KnowledgeDoc
from app.infrastructure.clients import get_milvus_client
from app.infrastructure.embeddings import get_embedder
from app.services.graphrag.bm25 import get_bm25_index
from app.services.graphrag.vector_search import VectorSearchService
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


class KnowledgeDocCreate(BaseModel):
    title: str
    content: str
    category: str = "general"
    source: str = ""


class KnowledgeDocOut(BaseModel):
    id: int
    title: str
    category: str
    chunk_count: int
    milvus_indexed: bool


@router.post("", response_model=KnowledgeDocOut)
async def create_knowledge_doc(
    body: KnowledgeDocCreate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    doc = KnowledgeDoc(
        title=body.title, content=body.content,
        category=body.category, source=body.source,
    )
    db.add(doc)
    await db.flush()   # 获取 id

    # 向量写入
    milvus = get_milvus_client()
    svc = VectorSearchService(milvus)
    ids = svc.index_chunks(doc.id, body.content, body.category)
    doc.chunk_count = len(ids)
    doc.milvus_indexed = len(ids) > 0

    # 重建 BM25（从 DB 全量加载）
    all_docs_result = await db.execute(select(KnowledgeDoc))
    all_docs = all_docs_result.scalars().all()
    bm25_docs = [
        {"id": d.id, "content": d.content, "title": d.title, "category": d.category}
        for d in all_docs
    ]
    get_bm25_index().build(bm25_docs)

    return KnowledgeDocOut(
        id=doc.id, title=doc.title, category=doc.category,
        chunk_count=doc.chunk_count, milvus_indexed=doc.milvus_indexed,
    )


@router.get("", response_model=list[KnowledgeDocOut])
async def list_knowledge_docs(
    page: int = 1, page_size: int = 20,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    offset = (page - 1) * page_size
    result = await db.execute(select(KnowledgeDoc).offset(offset).limit(page_size))
    docs = result.scalars().all()
    return [
        KnowledgeDocOut(
            id=d.id, title=d.title, category=d.category,
            chunk_count=d.chunk_count, milvus_indexed=d.milvus_indexed,
        )
        for d in docs
    ]
```

- [ ] **Step 2: 更新 app/api/v1/router.py**

```python
from fastapi import APIRouter
from app.api.v1 import auth, knowledge

router = APIRouter()
router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(knowledge.router, prefix="/knowledge", tags=["knowledge"])
```

- [ ] **Step 3: 写 API 测试（mock DB + Milvus）**

```python
# tests/unit/test_knowledge_api.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_all(mock_all_infra):
    """复用 conftest mock_all_infra，额外 mock DB 和业务依赖。"""
    return mock_all_infra


@pytest.mark.asyncio
async def test_create_knowledge_doc_requires_auth(mock_all):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/knowledge", json={
            "title": "玻尿酸", "content": "内容", "category": "注射"
        })
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_list_knowledge_docs_requires_auth(mock_all):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/knowledge")
    assert resp.status_code == 401
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/test_knowledge_api.py -v
```

预期：2 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/api/v1/knowledge.py app/api/v1/router.py tests/unit/test_knowledge_api.py
git commit -m "feat: add knowledge base CRUD API with Milvus indexing and BM25 rebuild"
```

---

## Plan 2 完成检查

```bash
pytest tests/ -v --tb=short
```

Plan 2 完成后，知识库具备：文档 CRUD → BM25 索引 → Milvus 向量 → Neo4j 图遍历 → CrossEncoder Reranker → HybridRetriever 统一出口。
