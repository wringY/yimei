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
