"""Unit tests for profile_update_node."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage
from app.agent.nodes.profile_update import profile_update_node
from app.agent.state import make_initial_state


@pytest.mark.asyncio
async def test_profile_update_no_customer_id_returns_empty():
    """无 customer_id 时应直接返回空 dict，不派发任务。"""
    state = make_initial_state("s", "u", "你好")
    state["customer_id"] = None

    with patch("worker.tasks.profile_sync.sync_profile_task") as mock_task:
        result = await profile_update_node(state)

    assert result == {}
    mock_task.delay.assert_not_called()


@pytest.mark.asyncio
async def test_profile_update_dispatches_celery_task():
    """有 customer_id 时应派发 Celery 任务，传递对话内容。"""
    state = make_initial_state("s", "u", "玻尿酸多少钱")
    state["customer_id"] = 42
    state["messages"] = [
        HumanMessage(content="玻尿酸多少钱"),
        AIMessage(content="玻尿酸价格约3000-8000元"),
    ]
    state["reflection_level"] = 2
    state["intent"] = "consultation"

    with patch("worker.tasks.profile_sync.sync_profile_task") as mock_task:
        result = await profile_update_node(state)

    assert result == {}
    mock_task.delay.assert_called_once()
    call_kwargs = mock_task.delay.call_args.kwargs
    assert call_kwargs["customer_id"] == 42
    assert call_kwargs["user_message"] == "玻尿酸多少钱"
    assert call_kwargs["assistant_message"] == "玻尿酸价格约3000-8000元"
    assert call_kwargs["reflection_level"] == 2
    assert call_kwargs["intent"] == "consultation"


@pytest.mark.asyncio
async def test_profile_update_extracts_messages_correctly():
    """验证从 messages 中正确提取最后一条用户消息和助手回答。"""
    state = make_initial_state("s", "u", "初始消息")
    state["customer_id"] = 1
    state["messages"] = [
        HumanMessage(content="第一轮问题"),
        AIMessage(content="第一轮回答"),
        HumanMessage(content="第二轮问题"),
        AIMessage(content="第二轮回答"),
    ]

    with patch("worker.tasks.profile_sync.sync_profile_task") as mock_task:
        await profile_update_node(state)

    call_kwargs = mock_task.delay.call_args.kwargs
    assert call_kwargs["user_message"] == "第二轮问题"
    assert call_kwargs["assistant_message"] == "第二轮回答"


@pytest.mark.asyncio
async def test_profile_update_handles_only_user_message():
    """只有用户消息（无助手回答）时不崩溃。"""
    state = make_initial_state("s", "u", "单条消息")
    state["customer_id"] = 1

    with patch("worker.tasks.profile_sync.sync_profile_task") as mock_task:
        result = await profile_update_node(state)

    assert result == {}
    mock_task.delay.assert_called_once()


@pytest.mark.asyncio
async def test_profile_update_degrades_on_celery_failure():
    """Celery 派发失败时不抛异常，返回空 dict。"""
    state = make_initial_state("s", "u", "测试")
    state["customer_id"] = 1

    with patch("worker.tasks.profile_sync.sync_profile_task") as mock_task:
        mock_task.delay.side_effect = Exception("Celery down")
        # 不应抛异常
        result = await profile_update_node(state)

    assert result == {}
