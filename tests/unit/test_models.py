"""Unit tests for SQLAlchemy ORM models (no DB connection required)."""

from app.repositories.mysql.models import (
    CrmFollowup,
    Customer,
    CustomerCluster,
    EpisodicMemory,
    KnowledgeDoc,
    LeadScoreHistory,
    LifecycleStage,
    LlmCallLog,
    ModelVersion,
    ProfileTimeline,
    Conversation,
)


def test_customer_defaults():
    c = Customer(name="张三")
    assert c.lead_score == 0.0
    assert c.is_active is True
    assert c.lifecycle_stage == LifecycleStage.new


def test_customer_cluster_enum_values():
    assert CustomerCluster.high_intent_high_value == "high_intent_high_value"
    assert CustomerCluster.silent_churn_risk == "silent_churn_risk"


def test_llm_call_log_fields():
    log = LlmCallLog(
        model="deepseek-chat",
        input_tokens=100,
        output_tokens=200,
        latency_ms=500,
    )
    assert log.model == "deepseek-chat"
    assert log.latency_ms == 500


def test_knowledge_doc_defaults():
    doc = KnowledgeDoc(title="玻尿酸介绍", content="玻尿酸是...")
    assert doc.milvus_indexed is False
    assert doc.chunk_count == 0
