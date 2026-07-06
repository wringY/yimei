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
