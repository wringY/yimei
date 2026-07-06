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


def test_delete_by_doc_id_calls_milvus_delete():
    mock_milvus = MagicMock()
    mock_milvus.delete.return_value = None

    with patch("app.services.graphrag.vector_search.get_embedder") as mock_emb_fn:
        mock_emb_fn.return_value = MagicMock()
        svc = VectorSearchService(mock_milvus)
        svc.delete_by_doc_id(doc_id=42)
        # 验证 delete 被调用且传入了正确的参数
        mock_milvus.delete.assert_called_once()
        # 验证调用的参数包含 collection 名称和 doc_id 的 filter 表达式
        call_args = mock_milvus.delete.call_args
        assert call_args[0][0] == "knowledge_chunks"  # COLLECTION 参数
        assert "doc_id == 42" in call_args[1]["filter_expr"]  # filter_expr 参数
