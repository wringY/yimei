"""Funnel & business analytics endpoints for admin dashboard."""

from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, case
from app.api.admin.deps import _require_admin
from app.repositories.mysql.base import get_async_session
from app.repositories.mysql.models import (
    Customer, Conversation, CrmFollowup, LeadScoreHistory, LifecycleStage,
)
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/funnel")
async def get_conversion_funnel(
    days: int = Query(30, ge=1, le=365, description="统计周期（天）"),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    """转化漏斗：各生命周期阶段的客户数 + 阶段间转化率。

    LifecycleStage: new → interested → consulting → hesitating → converted → repurchase
    """
    try:
        since = datetime.utcnow() - timedelta(days=days)

        # 各阶段客户数（近 N 天内有活跃记录）
        stage_counts = {}
        for stage in LifecycleStage:
            result = await db.execute(
                select(func.count()).where(
                    Customer.lifecycle_stage == stage,
                    Customer.is_active == True,  # noqa: E712
                    Customer.updated_at >= since,
                )
            )
            stage_counts[stage.value] = result.scalar_one()

        total = sum(stage_counts.values()) or 1

        # 计算阶段间转化率
        stages_order = [
            "new", "interested", "consulting", "hesitating", "converted", "repurchase"
        ]
        funnel = []
        prev_count = None
        for i, stage in enumerate(stages_order):
            count = stage_counts.get(stage, 0)
            conversion_from_prev = None
            if prev_count and prev_count > 0:
                conversion_from_prev = round(count / prev_count * 100, 1)
            conversion_from_start = round(count / total * 100, 1)
            funnel.append({
                "stage": stage,
                "stage_label": STAGE_LABELS.get(stage, stage),
                "count": count,
                "conversion_from_prev": conversion_from_prev,
                "conversion_from_start": conversion_from_start,
            })
            prev_count = count

        # 整体转化率（到成交）
        converted = stage_counts.get("converted", 0) + stage_counts.get("repurchase", 0)
        overall_conversion = round(converted / total * 100, 1) if total else 0

        return {
            "period_days": days,
            "total_active_customers": total,
            "funnel": funnel,
            "overall_conversion_rate": overall_conversion,
        }
    except Exception as e:
        logger.warning("funnel_query_failed", error=str(e))
        return {"error": str(e)}


@router.get("/project-popularity")
async def get_project_popularity(
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    """项目热度 TOP N：从近 N 天对话内容中提取被提及最多的项目类别。

    基于 conversations.messages 的关键词匹配统计。
    """
    try:
        since = datetime.utcnow() - timedelta(days=days)
        result = await db.execute(
            select(Conversation).where(Conversation.created_at >= since)
        )
        conversations = result.scalars().all()

        # 关键词 → 项目类别映射
        category_keywords = {
            "注射类": ["玻尿酸", "肉毒素", "水光针", "瘦脸针"],
            "仪器类": ["热玛吉", "超声刀", "热拉提", "射频"],
            "光电激光": ["光子嫩肤", "皮秒", "激光", "IPL"],
            "手术类": ["双眼皮", "鼻综合", "眼袋", "脂肪填充", "下颌角"],
        }
        category_counts = {cat: 0 for cat in category_keywords}

        for conv in conversations:
            messages = conv.messages or []
            text = " ".join(
                m.get("content", "") for m in messages if isinstance(m, dict)
            )
            for category, keywords in category_keywords.items():
                if any(kw in text for kw in keywords):
                    category_counts[category] += 1

        # 排序取 TOP N
        ranked = sorted(
            category_counts.items(), key=lambda x: x[1], reverse=True
        )[:limit]

        return {
            "period_days": days,
            "projects": [
                {"category": cat, "mention_count": cnt}
                for cat, cnt in ranked
            ],
        }
    except Exception as e:
        logger.warning("project_popularity_failed", error=str(e))
        return {"error": str(e)}


@router.get("/crm-stats")
async def get_crm_stats(
    days: int = Query(30, ge=1, le=365),
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    """CRM 跟进统计：待跟进/已完成/失败数量 + 完成率。"""
    try:
        since = datetime.utcnow() - timedelta(days=days)

        # 按状态统计
        status_counts = {}
        for status in ("pending", "done", "failed"):
            result = await db.execute(
                select(func.count()).where(
                    CrmFollowup.status == status,
                    CrmFollowup.created_at >= since,
                )
            )
            status_counts[status] = result.scalar_one()

        total = sum(status_counts.values()) or 1
        completion_rate = round(status_counts.get("done", 0) / total * 100, 1)

        # 平均跟进延迟（创建到执行）
        done_result = await db.execute(
            select(
                func.avg(
                    func.timestampdiff(
                        "HOUR", CrmFollowup.created_at, CrmFollowup.executed_at
                    )
                )
            ).where(
                CrmFollowup.status == "done",
                CrmFollowup.executed_at.isnot(None),
                CrmFollowup.created_at >= since,
            )
        )
        avg_delay_hours = done_result.scalar_one()
        if avg_delay_hours is None:
            avg_delay_hours = 0

        return {
            "period_days": days,
            "status_counts": status_counts,
            "total_followups": total,
            "completion_rate": completion_rate,
            "avg_followup_delay_hours": round(float(avg_delay_hours), 1),
        }
    except Exception as e:
        logger.warning("crm_stats_failed", error=str(e))
        return {"error": str(e)}


@router.get("/lead-score-distribution")
async def get_lead_score_distribution(
    db: AsyncSession = Depends(get_async_session),
    _user: dict = Depends(_require_admin),
):
    """Lead Score 分布 + 分群统计。"""
    try:
        # 分数段分布
        buckets = [
            ("0-30", 0, 30),
            ("31-60", 31, 60),
            ("61-80", 61, 80),
            ("81-100", 81, 100),
        ]
        score_dist = {}
        for label, lo, hi in buckets:
            result = await db.execute(
                select(func.count()).where(
                    Customer.lead_score >= lo,
                    Customer.lead_score <= hi,
                    Customer.is_active == True,  # noqa: E712
                )
            )
            score_dist[label] = result.scalar_one()

        # 分群统计
        from app.repositories.mysql.models import CustomerCluster
        cluster_counts = {}
        for cluster in CustomerCluster:
            result = await db.execute(
                select(func.count()).where(
                    Customer.cluster == cluster,
                    Customer.is_active == True,  # noqa: E712
                )
            )
            cluster_counts[cluster.value] = result.scalar_one()

        return {
            "score_distribution": score_dist,
            "cluster_distribution": cluster_counts,
        }
    except Exception as e:
        logger.warning("lead_score_dist_failed", error=str(e))
        return {"error": str(e)}


STAGE_LABELS = {
    "new": "初识",
    "interested": "意向",
    "consulting": "咨询中",
    "hesitating": "犹豫",
    "converted": "已成交",
    "repurchase": "复购",
}
