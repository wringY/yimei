from app.repositories.milvus.client import MilvusClient
from app.infrastructure.embeddings import get_embedder
from app.services.memory.manager import IMPORTANCE_THRESHOLD
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

COLLECTION = "user_memories"


class SemanticMemoryService:
    def __init__(self, milvus: MilvusClient):
        self._milvus = milvus

    def save(self, customer_id: int, content: str, importance: float = 0.5) -> bool:
        if importance < IMPORTANCE_THRESHOLD:
            return False
        try:
            embedder = get_embedder()
            vector = embedder.embed_one(content)
            self._milvus.insert(
                COLLECTION,
                [vector],
                [{"customer_id": customer_id, "content": content, "importance": importance, "memory_type": "semantic"}],
            )
            logger.info("semantic_memory_saved", customer_id=customer_id)
            return True
        except Exception as e:
            logger.warning("semantic_save_failed", error=str(e))
            return False

    def search(self, customer_id: int, query: str, top_k: int = 5) -> list[dict]:
        try:
            embedder = get_embedder()
            vector = embedder.embed_one(query)
            filter_expr = f"customer_id == {customer_id}"
            hits = self._milvus.search(COLLECTION, vector, top_k=top_k, filter_expr=filter_expr)
            return [
                {
                    "content": h.get("content", ""),
                    "importance": h.get("importance", 0),
                    "distance": h["distance"],
                }
                for h in hits
            ]
        except Exception as e:
            logger.warning("semantic_search_failed", error=str(e))
            return []
