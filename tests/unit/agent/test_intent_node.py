"""Unit tests for intent recognition node."""

import pytest
from langchain_core.messages import HumanMessage
from app.agent.nodes.intent import intent_node
from app.agent.state import make_initial_state


@pytest.mark.asyncio
async def test_intent_classified_as_booking():
    """Test that booking-related keywords trigger booking intent."""
    state = make_initial_state("s", "u", "我想预约下周来院咨询")
    result = await intent_node(state)
    assert result["intent"] == "booking"


@pytest.mark.asyncio
async def test_intent_classified_as_recommendation():
    """Test that recommendation-related keywords trigger recommendation intent."""
    state = make_initial_state("s", "u", "你觉得哪个项目比较适合我？")
    result = await intent_node(state)
    assert result["intent"] == "recommendation"


@pytest.mark.asyncio
async def test_intent_defaults_to_consultation():
    """Test that unmatched queries default to consultation intent."""
    state = make_initial_state("s", "u", "玻尿酸的效果怎么样")
    result = await intent_node(state)
    assert result["intent"] == "consultation"


@pytest.mark.asyncio
async def test_intent_node_handles_empty_messages():
    """Test that empty messages gracefully default to consultation."""
    state = make_initial_state("s", "u", "")
    state["messages"] = []
    result = await intent_node(state)
    assert result["intent"] == "consultation"
