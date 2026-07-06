"""
HybridRetriever 单元测试。
"""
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
