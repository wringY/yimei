"""
HybridRetriever — BM25 + Milvus + Neo4j + Reranker 统一编排模块。
"""
from app.services.graphrag.bm25 import get_bm25_index
from app.services.graphrag.vector_search import VectorSearchService
from app.services.graphrag.graph_traversal import GraphTraversalService
from app.services.graphrag.reranker import get_reranker
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

BM25_TOP_K = 20
VECTOR_TOP_K = 20
FINAL_TOP_N = 5


class HybridRetriever:
    def __init__(
        self,
        vector_svc: VectorSearchService,
        graph_svc: GraphTraversalService,
    ):
        self._vector = vector_svc
        self._graph = graph_svc

    async def retrieve(
        self, query: str, intent: str = "", user_profile: dict | None = None
    ) -> list[dict]:
        """
        三路检索 → 合并去重 → Reranker → Top-5。
        intent == 'complex' 时追加 Neo4j 多跳结果。
        """
        # 1. BM25
        try:
            bm25_results = get_bm25_index().search(query, top_k=BM25_TOP_K)
        except Exception as exc:
            logger.warning("bm25_search_failed", error=str(exc))
            bm25_results = []

        # 2. Milvus 向量检索
        try:
            vector_results = self._vector.search(query, top_k=VECTOR_TOP_K)
        except Exception as exc:
            logger.warning("vector_search_failed", error=str(exc))
            vector_results = []

        # 3. 合并（BM25 + Vector），按 content 前100字符去重
        seen_contents: set[str] = set()
        candidates: list[dict] = []
        for doc in bm25_results + vector_results:
            key = doc.get("content", "")[:100]
            if key not in seen_contents:
                seen_contents.add(key)
                candidates.append(doc)

        # 4. Neo4j 多跳（仅复杂意图）
        if intent == "complex" and candidates:
            try:
                top_entity = candidates[0].get("content", "")[:20]
                graph_results = await self._graph.multi_hop_search(top_entity)
                for g in graph_results:
                    path_text = " → ".join(str(n) for n in g.get("path_nodes", []))
                    if path_text not in seen_contents:
                        seen_contents.add(path_text)
                        candidates.append({"content": path_text, "source": "knowledge_graph"})
            except Exception as exc:
                logger.warning("graph_search_failed", error=str(exc))

        # 5. Reranker
        try:
            reranked = get_reranker().rerank(query, candidates, top_n=FINAL_TOP_N)
        except Exception as exc:
            logger.warning("reranker_failed", error=str(exc))
            reranked = candidates[:FINAL_TOP_N]

        logger.info(
            "retrieval_done",
            bm25_count=len(bm25_results),
            vector_count=len(vector_results),
            final_count=len(reranked),
            intent=intent,
        )
        # 上报 Prometheus：检索结果数分布
        try:
            from app.infrastructure.monitoring import RAG_RESULTS
            RAG_RESULTS.labels(intent=intent or "unknown").observe(len(reranked))
        except Exception:
            pass
        return reranked
