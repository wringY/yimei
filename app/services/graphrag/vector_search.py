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

    def delete_by_doc_id(self, doc_id: int) -> None:
        """删除指定文档的所有向量块。"""
        try:
            self._milvus.delete(COLLECTION, filter_expr=f'doc_id == {doc_id}')
            logger.info("chunks_deleted", doc_id=doc_id)
        except Exception as e:
            logger.error("vector_delete_failed", doc_id=doc_id, error=str(e))
