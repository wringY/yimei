"""
BM25 关键词检索模块 - 进程内内存索引，支持中文分词。
"""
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
        tokenized = [
            list(jieba.cut(d["content"] + " " + d.get("title", ""))) for d in docs
        ]
        self._index = BM25Okapi(tokenized)
        logger.info("bm25_index_built", doc_count=len(docs))

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        搜索查询，返回前 top_k 个最相关的文档。
        无结果时返回空列表。
        """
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
        """返回索引中的文档数。"""
        return len(self._docs)


def get_bm25_index() -> BM25Index:
    """获取全局 BM25 索引单例。"""
    global _bm25_instance
    if _bm25_instance is None:
        _bm25_instance = BM25Index()
    return _bm25_instance
