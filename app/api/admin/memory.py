from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.api.deps import require_jwt
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import EpisodicMemory
from app.infrastructure.clients import get_redis
from app.infrastructure.monitoring import get_logger

router = APIRouter()


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


@router.get("/{customer_id}")
async def get_customer_memory(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    result = await db.execute(
        select(EpisodicMemory)
        .where(EpisodicMemory.customer_id == customer_id)
        .order_by(EpisodicMemory.created_at.desc())
        .limit(50)
    )
    episodic = result.scalars().all()

    redis = get_redis()
    procedural = await redis.hgetall(f"proc_mem:{customer_id}")
    reflection = await redis.get(f"reflection:{customer_id}")

    return {
        "episodic": [
            {
                "id": m.id,
                "content": m.content,
                "importance": m.importance,
                "created_at": str(m.created_at),
            }
            for m in episodic
        ],
        "procedural": procedural,
        "reflection": reflection,
    }


@router.delete("/{customer_id}", status_code=204)
async def clear_customer_memory(
    customer_id: int,
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    # 删除情节记忆
    await db.execute(
        delete(EpisodicMemory).where(EpisodicMemory.customer_id == customer_id)
    )
    # 清 Redis 程序记忆 + Reflection
    redis = get_redis()
    await redis.delete(f"proc_mem:{customer_id}")
    await redis.delete(f"reflection:{customer_id}")
    # 注：语义记忆（Milvus）需通过 delete_by_customer_id 清理，此处记录 info
    get_logger(__name__).info("memory_cleared", customer_id=customer_id)
