import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from app.config import settings
from app.infrastructure.monitoring import setup_logging, setup_metrics
from app.infrastructure.clients import get_redis, get_neo4j_driver, get_milvus_client
from app.api.v1.router import router as v1_router
from app.api.admin.router import router as admin_router

logger = structlog.get_logger(__name__)


async def _ping_mysql() -> bool:
    try:
        from sqlalchemy import text
        from app.repositories.mysql.base import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception as e:
        structlog.get_logger(__name__).warning("mysql_ping_failed", error=str(e))
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("app_starting", env=settings.app_env, llm_provider=settings.llm_provider)
    # 预热 Milvus 集合（确保 collection 存在）
    milvus = get_milvus_client()
    milvus.ensure_collection("knowledge_chunks", dim=1536)
    milvus.ensure_collection("user_memories", dim=1536)

    # BM25 冷启动初始化：从 MySQL 加载已有文档
    try:
        from sqlalchemy import select
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.repositories.mysql.models import KnowledgeDoc
        from app.services.graphrag.bm25 import get_bm25_index

        async with AsyncSessionLocal() as session:
            result = await session.execute(select(KnowledgeDoc))
            docs = result.scalars().all()
            if docs:
                bm25_docs = [
                    {"id": d.id, "content": d.content, "title": d.title, "category": d.category}
                    for d in docs
                ]
                await asyncio.to_thread(get_bm25_index().build, bm25_docs)
                logger.info("bm25_initialized_on_startup", doc_count=len(docs))
            else:
                logger.info("bm25_startup_skip", reason="no_docs_in_db")
    except Exception as e:
        logger.warning("bm25_startup_failed", error=str(e))

    # 构建应用级单例：retriever + compiled graph
    try:
        from app.services.graphrag.vector_search import VectorSearchService
        from app.services.graphrag.graph_traversal import GraphTraversalService
        from app.services.graphrag.retriever import HybridRetriever
        from app.agent.graph import build_graph

        neo4j = get_neo4j_driver()
        vector_svc = VectorSearchService(milvus)
        graph_svc = GraphTraversalService(neo4j)
        retriever = HybridRetriever(vector_svc, graph_svc)
        compiled_graph = build_graph(None, retriever)
        app.state.retriever = retriever
        app.state.compiled_graph = compiled_graph
        logger.info("agent_graph_initialized")
    except Exception as e:
        logger.warning("agent_graph_init_failed", error=str(e))

    logger.info("app_ready")
    yield
    logger.info("app_stopping")
    redis = get_redis()
    await redis.close()
    neo4j = get_neo4j_driver()
    await neo4j.close()


app = FastAPI(
    title="医美智能咨询 Agent 平台",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:80", "http://127.0.0.1"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

setup_metrics(app)
app.include_router(v1_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/admin")


@app.get("/health", tags=["infra"])
async def health_check():
    redis = get_redis()
    neo4j = get_neo4j_driver()
    milvus = get_milvus_client()

    redis_ok, neo4j_ok, milvus_ok, mysql_ok = await asyncio.gather(
        redis.ping(),
        neo4j.ping(),
        asyncio.to_thread(milvus.ping),
        _ping_mysql(),
    )

    services = {
        "redis": "ok" if redis_ok else "error",
        "neo4j": "ok" if neo4j_ok else "error",
        "milvus": "ok" if milvus_ok else "error",
        "mysql": "ok" if mysql_ok else "error",
    }
    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}
