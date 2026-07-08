"""Profile sync task: async customer profile + memory + lead score update after conversation."""

import asyncio
import json
from worker.celery_app import celery_app
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


@celery_app.task(
    name="worker.tasks.profile_sync.sync_profile_task",
    bind=True,
    max_retries=3,
    default_retry_delay=30,
)
def sync_profile_task(
    self,
    customer_id: int,
    session_id: str,
    user_message: str = "",
    assistant_message: str = "",
    intent: str = "",
    reflection_level: int = 1,
):
    """对话结束后异步更新：情节记忆 + 程序记忆 + 对话历史 + Lead Score。"""
    try:
        asyncio.run(
            _sync_profile(
                customer_id,
                session_id,
                user_message,
                assistant_message,
                intent,
                reflection_level,
            )
        )
    except Exception as exc:
        logger.error("profile_sync_failed", customer_id=customer_id, error=str(exc))
        raise self.retry(exc=exc)


async def _sync_profile(
    customer_id: int,
    session_id: str,
    user_message: str,
    assistant_message: str,
    intent: str,
    reflection_level: int,
):
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.services.lead_score.model import get_lead_score_model
    from app.services.lead_score.trainer import FeatureExtractor
    from app.repositories.redis.client import RedisClient
    from app.repositories.mysql.models import Customer, Conversation, LeadScoreHistory
    from app.services.memory.episodic import EpisodicMemoryService
    from app.services.memory.manager import score_importance
    from sqlalchemy import select

    redis = RedisClient()

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Customer).where(Customer.id == customer_id))
        customer = result.scalar_one_or_none()
        if not customer:
            return

        # 1. 写入情节记忆（用户消息 + 助手回答摘要）
        episodic_svc = EpisodicMemoryService(db)
        if user_message:
            await episodic_svc.save(
                customer_id=customer_id,
                session_id=session_id,
                content=f"用户: {user_message}",
                importance=score_importance(user_message),
            )
        if assistant_message:
            await episodic_svc.save(
                customer_id=customer_id,
                session_id=session_id,
                content=f"助手: {assistant_message[:200]}",
                importance=0.4,  # 助手回答重要性较低
            )

        # 2. 更新程序记忆（行为计数）
        await _update_procedural(redis, customer_id, user_message, intent, reflection_level)

        # 3. 持久化对话历史到 conversations 表
        await _persist_conversation(
            db, customer_id, session_id, user_message, assistant_message, intent
        )

        # 4. 重算 Lead Score
        procedural_data = await redis.hgetall(f"proc_mem:{customer_id}")
        extractor = FeatureExtractor()
        features = extractor.extract(
            {
                "session_count": int(procedural_data.get("session_count", 0)),
                "price_inquiry_count": int(procedural_data.get("price_inquiry_count", 0)),
                "active_days": int(procedural_data.get("active_days", 0)),
                "intent_keyword_count": int(procedural_data.get("intent_keyword_count", 0)),
            },
            {"budget_min": customer.budget_min, "budget_max": customer.budget_max},
        )
        model = get_lead_score_model()
        score, cluster = model.predict(features)
        customer.lead_score = float(score)
        customer.cluster = cluster

        history = LeadScoreHistory(
            customer_id=customer_id,
            score=score,
            cluster=cluster,
            features=features,
        )
        db.add(history)
        await db.commit()

    logger.info(
        "profile_synced",
        customer_id=customer_id,
        score=score,
        reflection_level=reflection_level,
    )


async def _update_procedural(
    redis, customer_id: int, user_message: str, intent: str, reflection_level: int
) -> None:
    """更新程序记忆：对话次数、询价次数、意向词频。"""
    try:
        await redis.hincrby(f"proc_mem:{customer_id}", "session_count", 1)
        if user_message:
            # 询价关键词计数
            price_keywords = ["多少钱", "价格", "价位", "费用", "贵不贵"]
            price_hits = sum(1 for kw in price_keywords if kw in user_message)
            if price_hits > 0:
                await redis.hincrby(
                    f"proc_mem:{customer_id}", "price_inquiry_count", price_hits
                )
            # 意向关键词计数
            intent_keywords = ["想做", "预约", "推荐", "适合", "效果", "决定"]
            intent_hits = sum(1 for kw in intent_keywords if kw in user_message)
            if intent_hits > 0:
                await redis.hincrby(
                    f"proc_mem:{customer_id}", "intent_keyword_count", intent_hits
                )
    except Exception as e:
        logger.warning("procedural_update_failed", customer_id=customer_id, error=str(e))


async def _persist_conversation(
    db, customer_id, session_id, user_message, assistant_message, intent
) -> None:
    """持久化对话到 conversations 表（append 消息到现有 session 或新建）。"""
    try:
        from sqlalchemy import select
        from app.repositories.mysql.models import Conversation

        result = await db.execute(
            select(Conversation).where(Conversation.session_id == session_id)
        )
        conv = result.scalar_one_or_none()

        new_turn = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ]

        if conv:
            # 已有会话：追加消息
            existing = conv.messages or []
            existing.extend(new_turn)
            # messages 是 JSON 列，需重新赋值触发 SQLAlchemy 检测
            conv.messages = list(existing)
            if intent:
                conv.intent = intent
        else:
            # 新建会话
            conv = Conversation(
                session_id=session_id,
                customer_id=customer_id,
                messages=new_turn,
                intent=intent or None,
            )
            db.add(conv)
        await db.flush()
    except Exception as e:
        logger.warning("conversation_persist_failed", session_id=session_id, error=str(e))
