import asyncio
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import KnowledgeDoc
from app.infrastructure.clients import get_milvus_client
from app.infrastructure.embeddings import get_embedder
from app.services.graphrag.bm25 import get_bm25_index
from app.services.graphrag.vector_search import VectorSearchService
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


class KnowledgeDocCreate(BaseModel):
    title: str
    content: str
    category: str = "general"
    source: str = ""


class KnowledgeDocOut(BaseModel):
    id: int
    title: str
    category: str
    chunk_count: int
    milvus_indexed: bool


@router.post("", response_model=KnowledgeDocOut)
async def create_knowledge_doc(
    body: KnowledgeDocCreate,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    doc = KnowledgeDoc(
        title=body.title, content=body.content,
        category=body.category, source=body.source,
    )
    db.add(doc)
    await db.flush()   # 获取 id

    # 向量写入
    milvus = get_milvus_client()
    svc = VectorSearchService(milvus)
    ids = await asyncio.to_thread(svc.index_chunks, doc.id, body.content, body.category)
    doc.chunk_count = len(ids)
    doc.milvus_indexed = len(ids) > 0

    # 重建 BM25（从 DB 全量加载）
    all_docs_result = await db.execute(select(KnowledgeDoc))
    all_docs = all_docs_result.scalars().all()
    bm25_docs = [
        {"id": d.id, "content": d.content, "title": d.title, "category": d.category}
        for d in all_docs
    ]
    await asyncio.to_thread(get_bm25_index().build, bm25_docs)

    return KnowledgeDocOut(
        id=doc.id, title=doc.title, category=doc.category,
        chunk_count=doc.chunk_count, milvus_indexed=doc.milvus_indexed,
    )


@router.get("", response_model=list[KnowledgeDocOut])
async def list_knowledge_docs(
    page: int = 1, page_size: int = 20,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(require_jwt),
):
    offset = (page - 1) * page_size
    result = await db.execute(select(KnowledgeDoc).offset(offset).limit(page_size))
    docs = result.scalars().all()
    return [
        KnowledgeDocOut(
            id=d.id, title=d.title, category=d.category,
            chunk_count=d.chunk_count, milvus_indexed=d.milvus_indexed,
        )
        for d in docs
    ]
