"""
一键导入 Mock 数据到 MySQL + Milvus + Neo4j。
用法：python data/mock/seed.py
"""
import asyncio
import json
import sys
from pathlib import Path

# 确保 app 包在 path 中
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


async def seed_mysql():
    from app.repositories.mysql.base import AsyncSessionLocal, _engine
    from app.repositories.mysql.models import Base, Customer, KnowledgeDoc
    from sqlalchemy import select, func

    # 建表
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ MySQL 建表完成")

    async with AsyncSessionLocal() as db:
        # 检查是否已有数据
        count = (await db.execute(select(func.count()).select_from(Customer))).scalar_one()
        if count > 0:
            print("ℹ️  MySQL 已有客户数据，跳过导入")
            return

        # 导入客户
        customers_data = json.loads((Path(__file__).parent / "customers.json").read_text())
        for c in customers_data:
            db.add(Customer(**c))

        # 导入知识文档
        docs_data = json.loads((Path(__file__).parent / "knowledge_docs.json").read_text())
        for d in docs_data:
            db.add(KnowledgeDoc(**d, chunk_count=0, milvus_indexed=False))

        await db.commit()
    print(f"✅ MySQL 导入 {len(customers_data)} 客户，{len(docs_data)} 知识文档")


def seed_neo4j():
    async def _run_neo4j():
        from app.repositories.neo4j.client import Neo4jClient

        client = Neo4jClient()
        # 检查是否已有数据
        check_result = await client.run_query("MATCH (p:Project) RETURN count(p) as cnt")
        if check_result and check_result[0].get("cnt", 0) > 0:
            print("ℹ️  Neo4j 已有数据，跳过导入")
            await client.close()
            return
        # 按分号分割执行
        cypher = (Path(__file__).parent / "neo4j_graph.cypher").read_text()
        statements = [s.strip() for s in cypher.split(";") if s.strip() and not s.strip().startswith("//")]
        for stmt in statements:
            try:
                await client.run_query(stmt)
            except Exception as e:
                print(f"  ⚠️  Neo4j 语句失败（跳过）: {e}")
        await client.close()
        print(f"✅ Neo4j 导入完成")

    asyncio.run(_run_neo4j())


def seed_milvus():
    from app.infrastructure.clients import get_milvus_client

    milvus = get_milvus_client()
    milvus.ensure_collection("knowledge_chunks", dim=1536)
    milvus.ensure_collection("user_memories", dim=1536)
    print("✅ Milvus 集合初始化完成（向量需通过知识库 API 上传后生成）")


if __name__ == "__main__":
    print("🚀 开始导入 Mock 数据...")
    asyncio.run(seed_mysql())
    seed_neo4j()
    seed_milvus()
    print("🎉 Mock 数据导入完成！")
