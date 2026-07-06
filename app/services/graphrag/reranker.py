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
