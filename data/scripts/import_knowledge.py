"""
生产知识库批量导入脚本。
用法：python data/scripts/import_knowledge.py --file /path/to/knowledge.json

JSON 格式：[{"title": "...", "content": "...", "category": "...", "source": "..."}]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


async def import_knowledge(file_path: str):
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, KnowledgeDoc
    from app.infrastructure.clients import get_milvus_client
    from app.services.graphrag.vector_search import VectorSearchService
    from app.services.graphrag.bm25 import get_bm25_index

    docs = json.loads(Path(file_path).read_text(encoding="utf-8"))
    print(f"📄 待导入文档：{len(docs)} 条")

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    milvus = get_milvus_client()
    vector_svc = VectorSearchService(milvus)

    async with AsyncSessionLocal() as db:
        db_docs = []
        for i, d in enumerate(docs, 1):
            doc = KnowledgeDoc(
                title=d["title"], content=d["content"],
                category=d.get("category", "general"),
                source=d.get("source", ""),
            )
            db.add(doc)
            await db.flush()

            ids = vector_svc.index_chunks(doc.id, d["content"], d.get("category", "general"))
            doc.chunk_count = len(ids)
            doc.milvus_indexed = len(ids) > 0
            db_docs.append(doc)
            print(f"  [{i}/{len(docs)}] {d['title']} — {len(ids)} chunks")

        # 重建 BM25
        bm25_data = [{"id": d.id, "content": d.content, "title": d.title, "category": d.category} for d in db_docs]
        get_bm25_index().build(bm25_data)
        await db.commit()
    print(f"✅ 导入完成！{len(docs)} 条文档已写入 MySQL + Milvus，BM25 索引已重建。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量导入知识库文档")
    parser.add_argument("--file", required=True, help="JSON 文件路径")
    args = parser.parse_args()
    asyncio.run(import_knowledge(args.file))
