"""SQLAlchemy 2.0 ORM models for the 医美 Agent Platform.

Defaults are defined both as ``mapped_column(default=...)`` (applied on
INSERT) and as Python ``__init__`` keyword-argument defaults so that
freshly-constructed instances carry the correct values without a DB flush.
"""

from __future__ import annotations

from datetime import datetime
import enum
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    Enum as SAEnum,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class LifecycleStage(str, enum.Enum):
    new = "new"
    interested = "interested"
    consulting = "consulting"
    hesitating = "hesitating"
    converted = "converted"
    repurchase = "repurchase"


class CustomerCluster(str, enum.Enum):
    high_intent_high_value = "high_intent_high_value"
    high_intent_low_budget = "high_intent_low_budget"
    low_intent_high_potential = "low_intent_high_potential"
    silent_churn_risk = "silent_churn_risk"


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[Optional[str]] = mapped_column(String(100))
    phone: Mapped[Optional[str]] = mapped_column(String(20), unique=True, index=True)
    age: Mapped[Optional[int]] = mapped_column(Integer)
    gender: Mapped[Optional[str]] = mapped_column(String(10))
    allergy_history: Mapped[Optional[str]] = mapped_column(Text)
    surgery_records: Mapped[Optional[dict]] = mapped_column(JSON)
    budget_min: Mapped[Optional[float]] = mapped_column(Float)
    budget_max: Mapped[Optional[float]] = mapped_column(Float)
    lifecycle_stage: Mapped[LifecycleStage] = mapped_column(
        SAEnum(LifecycleStage), default=LifecycleStage.new
    )
    lead_score: Mapped[float] = mapped_column(Float, default=0.0)
    cluster: Mapped[Optional[CustomerCluster]] = mapped_column(SAEnum(CustomerCluster))
    inferred_profile: Mapped[Optional[dict]] = mapped_column(JSON)  # 推断画像
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    conversations: Mapped[list[Conversation]] = relationship(back_populates="customer")
    episodic_memories: Mapped[list[EpisodicMemory]] = relationship(
        back_populates="customer"
    )
    profile_timeline: Mapped[list[ProfileTimeline]] = relationship(
        back_populates="customer"
    )
    crm_followups: Mapped[list[CrmFollowup]] = relationship(back_populates="customer")
    lead_score_history: Mapped[list[LeadScoreHistory]] = relationship(
        back_populates="customer"
    )

    def __init__(self, **kwargs):
        kwargs.setdefault("lead_score", 0.0)
        kwargs.setdefault("is_active", True)
        kwargs.setdefault("lifecycle_stage", LifecycleStage.new)
        super().__init__(**kwargs)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    messages: Mapped[Optional[list]] = mapped_column(JSON)  # list of {role, content}
    intent: Mapped[Optional[str]] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    customer: Mapped[Customer] = relationship(back_populates="conversations")


class EpisodicMemory(Base):
    __tablename__ = "episodic_memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    content: Mapped[str] = mapped_column(Text)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped[Customer] = relationship(back_populates="episodic_memories")


class ProfileTimeline(Base):
    __tablename__ = "profile_timeline"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    diff: Mapped[dict] = mapped_column(JSON)  # {"field": {"old": ..., "new": ...}}
    trigger: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped[Customer] = relationship(back_populates="profile_timeline")


class CrmFollowup(Base):
    __tablename__ = "crm_followups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    action: Mapped[str] = mapped_column(String(100))
    script: Mapped[Optional[str]] = mapped_column(Text)  # LLM 生成的话术
    status: Mapped[str] = mapped_column(
        String(20), default="pending"
    )  # pending/done/failed
    scheduled_at: Mapped[Optional[datetime]] = mapped_column(DateTime, index=True)
    executed_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped[Customer] = relationship(back_populates="crm_followups")


class LeadScoreHistory(Base):
    __tablename__ = "lead_score_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    score: Mapped[float] = mapped_column(Float)
    cluster: Mapped[Optional[CustomerCluster]] = mapped_column(SAEnum(CustomerCluster))
    features: Mapped[Optional[dict]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped[Customer] = relationship(back_populates="lead_score_history")


class KnowledgeDoc(Base):
    __tablename__ = "knowledge_docs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    category: Mapped[Optional[str]] = mapped_column(String(100), index=True)
    source: Mapped[Optional[str]] = mapped_column(String(200))
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    milvus_indexed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    def __init__(self, **kwargs):
        kwargs.setdefault("chunk_count", 0)
        kwargs.setdefault("milvus_indexed", False)
        super().__init__(**kwargs)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(50))  # xgboost / kmeans
    version: Mapped[int] = mapped_column(Integer)
    file_path: Mapped[str] = mapped_column(String(500))
    metrics: Mapped[Optional[dict]] = mapped_column(JSON)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class LlmCallLog(Base):
    __tablename__ = "llm_call_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    customer_id: Mapped[Optional[int]] = mapped_column(Integer, index=True)
    node_name: Mapped[Optional[str]] = mapped_column(String(100))
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
