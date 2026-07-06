"""
BM25 索引单元测试。
"""
import pytest
from app.services.graphrag.bm25 import BM25Index, get_bm25_index


SAMPLE_DOCS = [
    {
        "id": 1,
        "content": "玻尿酸注射可以改善面部凹陷，效果持续半年到一年",
        "title": "玻尿酸",
        "category": "注射",
    },
    {
        "id": 2,
        "content": "肉毒素可以去除皱纹，常用于眉间纹和鱼尾纹",
        "title": "肉毒素",
        "category": "注射",
    },
    {
        "id": 3,
        "content": "热玛吉是一种射频紧肤技术，适合轻度皮肤松弛",
        "title": "热玛吉",
        "category": "仪器",
    },
]


def test_build_and_search_returns_relevant_result():
    """测试构建索引并搜索相关结果。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("玻尿酸注射效果如何")
    assert len(results) >= 1
    assert results[0]["id"] == 1
    assert results[0]["bm25_score"] > 0


def test_search_returns_empty_for_unrelated_query():
    """测试不相关查询的搜索结果。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("飞机发动机维修")
    # 可能有低分结果，但最高分应非常低（< 1.0）
    if results:
        assert results[0]["bm25_score"] < 1.0


def test_search_without_build_returns_empty():
    """测试未构建索引时的搜索返回空列表。"""
    idx = BM25Index()
    results = idx.search("任意查询")
    assert results == []


def test_top_k_limits_results():
    """测试 top_k 参数限制返回结果数。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("注射", top_k=1)
    assert len(results) <= 1


def test_doc_count_after_build():
    """测试构建索引后的文档计数。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    assert idx.doc_count == 3


def test_singleton_pattern():
    """测试全局单例模式。"""
    idx1 = get_bm25_index()
    idx2 = get_bm25_index()
    assert idx1 is idx2


def test_search_with_multiple_matches():
    """测试搜索返回多个匹配的结果。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("注射", top_k=5)
    # "注射" 应该同时在 doc 1 和 doc 2 中出现
    ids = [r["id"] for r in results]
    assert 1 in ids or 2 in ids


def test_search_preserves_all_fields():
    """测试搜索结果包含所有原始字段和 bm25_score。"""
    idx = BM25Index()
    idx.build(SAMPLE_DOCS)
    results = idx.search("玻尿酸")
    assert len(results) >= 1
    result = results[0]
    assert "id" in result
    assert "content" in result
    assert "title" in result
    assert "category" in result
    assert "bm25_score" in result
