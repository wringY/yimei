import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from app.config import settings
from app.infrastructure.monitoring import setup_logging, setup_metrics
from app.infrastructure.clients import get_redis, get_neo4j_driver, get_milvus_client
from app.api.v1.router import router as v1_router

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
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

setup_metrics(app)
app.include_router(v1_router, prefix="/api/v1")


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
