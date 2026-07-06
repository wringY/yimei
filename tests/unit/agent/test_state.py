"""Unit tests for AgentState and make_initial_state factory."""

import pytest
from langchain_core.messages import HumanMessage
from app.agent.state import AgentState, make_initial_state


class TestMakeInitialState:
    """Tests for make_initial_state factory function."""

    def test_make_initial_state_sets_defaults(self):
        """Verify default values are set correctly."""
        state = make_initial_state("sess1", "user1", "你好")

        assert state["session_id"] == "sess1"
        assert state["user_id"] == "user1"
        assert state["customer_id"] is None
        assert state["intent"] == "consultation"
        assert state["reflection_level"] == 1
        assert state["lead_score"] == 0.0
        assert state["node_errors"] == []
        assert state["generated_tokens"] == []
        assert state["retrieval_results"] == []
        assert state["memory_context"] is None
        assert state["reflection_output"] == {}

    def test_make_initial_state_wraps_message(self):
        """Verify user message is wrapped in HumanMessage."""
        state = make_initial_state("sess1", "user1", "玻尿酸多少钱")

        assert len(state["messages"]) == 1
        assert isinstance(state["messages"][0], HumanMessage)
        assert state["messages"][0].content == "玻尿酸多少钱"

    def test_make_initial_state_with_customer_id(self):
        """Verify customer_id is set when provided."""
        state = make_initial_state("sess1", "user1", "你好", customer_id=12345)

        assert state["customer_id"] == 12345

    def test_agent_state_is_dict_like(self):
        """Verify AgentState behaves like a dict with expected keys."""
        state = make_initial_state("s", "u", "hi")

        # Check all required keys exist
        assert "session_id" in state
        assert "user_id" in state
        assert "customer_id" in state
        assert "messages" in state
        assert "intent" in state
        assert "memory_context" in state
        assert "retrieval_results" in state
        assert "reflection_level" in state
        assert "reflection_output" in state
        assert "lead_score" in state
        assert "generated_tokens" in state
        assert "node_errors" in state

    def test_make_initial_state_different_messages(self):
        """Verify different user messages are handled correctly."""
        messages = [
            "你好",
            "玻尿酸多少钱",
            "我想预约",
            "consultation request",
            "想做双眼皮，费用是多少？",
        ]

        for msg in messages:
            state = make_initial_state("sess", "user", msg)
            assert len(state["messages"]) == 1
            assert state["messages"][0].content == msg
            assert isinstance(state["messages"][0], HumanMessage)

    def test_make_initial_state_session_and_user_id_unique(self):
        """Verify different session and user IDs create independent states."""
        state1 = make_initial_state("sess1", "user1", "msg1")
        state2 = make_initial_state("sess2", "user2", "msg2")

        assert state1["session_id"] != state2["session_id"]
        assert state1["user_id"] != state2["user_id"]
        assert state1["messages"][0].content != state2["messages"][0].content
