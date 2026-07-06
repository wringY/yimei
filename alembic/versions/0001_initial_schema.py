"""initial_schema

Revision ID: 0001
Revises:
Create Date: 2026-07-06 00:00:00.000000

Hand-written migration covering all 9 tables for the 医美 Agent Platform.
Generated manually because the local environment may not have a running MySQL
instance.  `alembic upgrade head` will apply this against a live database.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # 1. customers
    # ------------------------------------------------------------------
    op.create_table(
        "customers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(100), nullable=True),
        sa.Column("phone", sa.String(20), nullable=True),
        sa.Column("age", sa.Integer(), nullable=True),
        sa.Column("gender", sa.String(10), nullable=True),
        sa.Column("allergy_history", sa.Text(), nullable=True),
        sa.Column("surgery_records", sa.JSON(), nullable=True),
        sa.Column("budget_min", sa.Float(), nullable=True),
        sa.Column("budget_max", sa.Float(), nullable=True),
        sa.Column(
            "lifecycle_stage",
            sa.Enum(
                "new",
                "interested",
                "consulting",
                "hesitating",
                "converted",
                "repurchase",
                name="lifecyclestage",
            ),
            nullable=False,
        ),
        sa.Column("lead_score", sa.Float(), nullable=False),
        sa.Column(
            "cluster",
            sa.Enum(
                "high_intent_high_value",
                "high_intent_low_budget",
                "low_intent_high_potential",
                "silent_churn_risk",
                name="customercluster",
            ),
            nullable=True,
        ),
        sa.Column("inferred_profile", sa.JSON(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("phone"),
    )
    op.create_index(op.f("ix_customers_phone"), "customers", ["phone"], unique=True)

    # ------------------------------------------------------------------
    # 2. conversations
    # ------------------------------------------------------------------
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("messages", sa.JSON(), nullable=True),
        sa.Column("intent", sa.String(50), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id"),
    )
    op.create_index(
        op.f("ix_conversations_session_id"), "conversations", ["session_id"], unique=True
    )
    op.create_index(
        op.f("ix_conversations_customer_id"), "conversations", ["customer_id"], unique=False
    )

    # ------------------------------------------------------------------
    # 3. episodic_memories
    # ------------------------------------------------------------------
    op.create_table(
        "episodic_memories",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("importance", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_episodic_memories_customer_id"),
        "episodic_memories",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_episodic_memories_session_id"),
        "episodic_memories",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_episodic_memories_expires_at"),
        "episodic_memories",
        ["expires_at"],
        unique=False,
    )

    # ------------------------------------------------------------------
    # 4. profile_timeline
    # ------------------------------------------------------------------
    op.create_table(
        "profile_timeline",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("diff", sa.JSON(), nullable=False),
        sa.Column("trigger", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_profile_timeline_customer_id"),
        "profile_timeline",
        ["customer_id"],
        unique=False,
    )

    # ------------------------------------------------------------------
    # 5. crm_followups
    # ------------------------------------------------------------------
    op.create_table(
        "crm_followups",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("action", sa.String(100), nullable=False),
        sa.Column("script", sa.Text(), nullable=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("scheduled_at", sa.DateTime(), nullable=True),
        sa.Column("executed_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_crm_followups_customer_id"), "crm_followups", ["customer_id"], unique=False
    )
    op.create_index(
        op.f("ix_crm_followups_scheduled_at"), "crm_followups", ["scheduled_at"], unique=False
    )

    # ------------------------------------------------------------------
    # 6. lead_score_history
    # ------------------------------------------------------------------
    op.create_table(
        "lead_score_history",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column(
            "cluster",
            sa.Enum(
                "high_intent_high_value",
                "high_intent_low_budget",
                "low_intent_high_potential",
                "silent_churn_risk",
                name="customercluster",
            ),
            nullable=True,
        ),
        sa.Column("features", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_lead_score_history_customer_id"),
        "lead_score_history",
        ["customer_id"],
        unique=False,
    )

    # ------------------------------------------------------------------
    # 7. knowledge_docs
    # ------------------------------------------------------------------
    op.create_table(
        "knowledge_docs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("category", sa.String(100), nullable=True),
        sa.Column("source", sa.String(200), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("milvus_indexed", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_knowledge_docs_category"), "knowledge_docs", ["category"], unique=False
    )

    # ------------------------------------------------------------------
    # 8. model_versions
    # ------------------------------------------------------------------
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_type", sa.String(50), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("file_path", sa.String(500), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    # ------------------------------------------------------------------
    # 9. llm_call_logs
    # ------------------------------------------------------------------
    op.create_table(
        "llm_call_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(64), nullable=True),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column("node_name", sa.String(100), nullable=True),
        sa.Column("model", sa.String(100), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_llm_call_logs_session_id"), "llm_call_logs", ["session_id"], unique=False
    )
    op.create_index(
        op.f("ix_llm_call_logs_customer_id"), "llm_call_logs", ["customer_id"], unique=False
    )


def downgrade() -> None:
    op.drop_table("llm_call_logs")
    op.drop_table("model_versions")
    op.drop_table("knowledge_docs")
    op.drop_table("lead_score_history")
    op.drop_table("crm_followups")
    op.drop_table("profile_timeline")
    op.drop_table("episodic_memories")
    op.drop_table("conversations")
    op.drop_table("customers")
    # Drop enum types (needed for PostgreSQL; MySQL ignores this)
    op.execute("DROP TYPE IF EXISTS lifecyclestage")
    op.execute("DROP TYPE IF EXISTS customercluster")
