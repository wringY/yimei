from pymilvus import MilvusClient as _MilvusClient, DataType
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class MilvusClient:
    def __init__(self):
        self._client = _MilvusClient(
            uri=f"http://{settings.milvus_host}:{settings.milvus_port}"
        )

    def ensure_collection(self, name: str, dim: int) -> None:
        """若集合不存在则创建。"""
        try:
            if self._client.has_collection(name):
                return
            schema = self._client.create_schema(auto_id=True, enable_dynamic_field=True)
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
            index_params = self._client.prepare_index_params()
            index_params.add_index("vector", metric_type="COSINE", index_type="HNSW")
            self._client.create_collection(
                collection_name=name, schema=schema, index_params=index_params
            )
            logger.info("milvus_collection_created", collection=name, dim=dim)
        except Exception as e:
            logger.warning("milvus_ensure_collection_failed", collection=name, error=str(e))

    def insert(
        self, collection: str, vectors: list[list[float]], payloads: list[dict]
    ) -> list[int]:
        """批量插入向量，返回生成的 ID 列表。"""
        try:
            data = [{"vector": v, **p} for v, p in zip(vectors, payloads)]
            result = self._client.insert(collection_name=collection, data=data)
            return result["ids"]
        except Exception as e:
            logger.warning("milvus_insert_failed", collection=collection, error=str(e))
            return []

    def search(
        self,
        collection: str,
        vector: list[float],
        top_k: int = 20,
        filter_expr: str = "",
    ) -> list[dict]:
        """ANN 检索，返回 [{"id": ..., "distance": ..., **payload}]。"""
        try:
            results = self._client.search(
                collection_name=collection,
                data=[vector],
                limit=top_k,
                filter=filter_expr,
                output_fields=["*"],
            )
            hits = []
            for hit in results[0]:
                item = {"id": hit["id"], "distance": hit["distance"]}
                item.update(hit.get("entity", {}))
                hits.append(item)
            return hits
        except Exception as e:
            logger.warning("milvus_search_failed", collection=collection, error=str(e))
            return []

    def delete(self, collection: str, filter_expr: str) -> None:
        """按 filter 表达式删除向量记录。"""
        try:
            self._client.delete(collection_name=collection, filter=filter_expr)
            logger.info("milvus_deleted", collection=collection, filter=filter_expr[:50])
        except Exception as e:
            logger.warning("milvus_delete_failed", collection=collection, error=str(e))

    def ping(self) -> bool:
        try:
            self._client.list_collections()
            return True
        except Exception as e:
            logger.warning("milvus_ping_failed", error=str(e))
            return False
