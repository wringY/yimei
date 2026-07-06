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
