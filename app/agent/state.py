"""AgentState TypedDict and initial state factory for LangGraph workflow."""

from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from app.services.memory.manager import MemoryContext


class AgentState(TypedDict):
    """
    Shared state structure for all LangGraph nodes.

    Attributes:
        session_id: Conversation session identifier
        user_id: User identifier
        customer_id: Customer ID (optional, for logged-in users)

        messages: Conversation message history with LangGraph append semantics

        intent: Detected user intent (consultation, recommendation, booking, complaint, complex)

        memory_context: Loaded memory context from episodic/semantic/procedural/factual stores

        retrieval_results: Retrieved documents/knowledge results from RAG

        reflection_level: Reasoning depth (1, 2, or 3)
        reflection_output: Memory reflection processing results

        lead_score: User lead score (from database)

        generated_tokens: Generated response tokens (for streaming aggregation)
        node_errors: Node-level error messages
    """

    # Basic identifiers
    session_id: str
    user_id: str
    customer_id: int | None

    # Message history (LangGraph append semantics)
    messages: Annotated[list[BaseMessage], add_messages]

    # Intent detection
    intent: str  # consultation / recommendation / booking / complaint / complex

    # Memory context
    memory_context: MemoryContext | None

    # Retrieval results
    retrieval_results: list[dict]

    # Rewritten query for better retrieval (query rewrite node output)
    rewritten_query: str

    # Reasoning level and output
    reflection_level: int  # 1 / 2 / 3
    reflection_output: dict  # Memory Reflection processing results

    # Lead Score (loaded from DB)
    lead_score: float

    # Generated output (streaming token list, merged at the end)
    generated_tokens: list[str]

    # Error tracking (node-level)
    node_errors: list[str]


def make_initial_state(
    session_id: str,
    user_id: str,
    user_message: str,
    customer_id: int | None = None,
) -> AgentState:
    """
    Factory function to create initial AgentState for a new conversation.

    Args:
        session_id: Unique conversation session identifier
        user_id: User identifier
        user_message: Initial user message content
        customer_id: Optional customer ID for logged-in users

    Returns:
        AgentState: Initialized state dict with defaults
    """
    return AgentState(
        session_id=session_id,
        user_id=user_id,
        customer_id=customer_id,
        messages=[HumanMessage(content=user_message)],
        intent="consultation",
        memory_context=None,
        retrieval_results=[],
        rewritten_query="",
        reflection_level=1,
        reflection_output={},
        lead_score=0.0,
        generated_tokens=[],
        node_errors=[],
    )
