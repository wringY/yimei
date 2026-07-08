"""Unit tests for LLM call tracker."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_tracked_ainvoke_records_tokens_from_usage_metadata():
    mock_llm = MagicMock()
    mock_llm.model_name = "deepseek-chat"
    mock_response = MagicMock()
    mock_response.content = "回答内容"
    mock_response.usage_metadata = {"input_tokens": 100, "output_tokens": 50}
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.infrastructure.llm_tracker.LLM_CALLS_TOTAL") as mock_calls,
        patch("app.infrastructure.llm_tracker.LLM_INPUT_TOKENS_TOTAL") as mock_in,
        patch("app.infrastructure.llm_tracker.LLM_OUTPUT_TOKENS_TOTAL") as mock_out,
        patch("app.infrastructure.llm_tracker.LLM_LATENCY_MS") as mock_lat,
    ):
        mock_db = AsyncMock()
        mock_db.commit = AsyncMock()
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

        from app.infrastructure.llm_tracker import tracked_ainvoke

        result = await tracked_ainvoke(
            mock_llm, [], node_name="test", session_id="s1", customer_id=1, level="l2"
        )

    assert result is mock_response
    mock_calls.labels.assert_called_once_with(model="deepseek-chat", node_name="test", level="l2")
    mock_calls.labels.return_value.inc.assert_called_once()
    mock_in.labels.return_value.inc.assert_called_once_with(100)
    mock_out.labels.return_value.inc.assert_called_once_with(50)


@pytest.mark.asyncio
async def test_tracked_ainvoke_falls_back_to_estimation_without_usage():
    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4o"
    mock_response = MagicMock()
    mock_response.content = "回答"
    mock_response.usage_metadata = None
    mock_response.response_metadata = {}
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    from langchain_core.messages import HumanMessage

    messages = [HumanMessage(content="这是一个测试问题")]

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal"),
        patch("app.infrastructure.llm_tracker.LLM_CALLS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_INPUT_TOKENS_TOTAL") as mock_in,
        patch("app.infrastructure.llm_tracker.LLM_OUTPUT_TOKENS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_LATENCY_MS"),
    ):
        from app.infrastructure.llm_tracker import tracked_ainvoke

        await tracked_ainvoke(mock_llm, messages, node_name="test")

    # 估算的 input_tokens 应 > 0
    mock_in.labels.return_value.inc.assert_called_once()
    args, _ = mock_in.labels.return_value.inc.call_args
    assert args[0] > 0


@pytest.mark.asyncio
async def test_tracked_ainvoke_does_not_raise_on_persist_failure():
    mock_llm = MagicMock()
    mock_llm.model_name = "deepseek-chat"
    mock_response = MagicMock()
    mock_response.content = "ok"
    mock_response.usage_metadata = {"input_tokens": 10, "output_tokens": 5}
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal", side_effect=Exception("DB down")),
        patch("app.infrastructure.llm_tracker.LLM_CALLS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_INPUT_TOKENS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_OUTPUT_TOKENS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_LATENCY_MS"),
    ):
        from app.infrastructure.llm_tracker import tracked_ainvoke

        # 不应抛异常
        result = await tracked_ainvoke(mock_llm, [], node_name="test")
        assert result is mock_response


@pytest.mark.asyncio
async def test_tracked_astream_yields_chunks_and_records():
    mock_llm = MagicMock()
    mock_llm.model_name = "deepseek-chat"

    async def fake_astream(messages):
        for token in ["你好", "，", "世界"]:
            chunk = MagicMock()
            chunk.content = token
            chunk.tool_call_chunks = None
            yield chunk

    mock_llm.astream = fake_astream

    with (
        patch("app.repositories.mysql.base.AsyncSessionLocal"),
        patch("app.infrastructure.llm_tracker.LLM_CALLS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_INPUT_TOKENS_TOTAL"),
        patch("app.infrastructure.llm_tracker.LLM_OUTPUT_TOKENS_TOTAL") as mock_out,
        patch("app.infrastructure.llm_tracker.LLM_LATENCY_MS"),
    ):
        from app.infrastructure.llm_tracker import tracked_astream

        tokens = []
        async for chunk in tracked_astream(mock_llm, [], node_name="stream_test"):
            tokens.append(chunk.content)

    assert tokens == ["你好", "，", "世界"]
    mock_out.labels.return_value.inc.assert_called_once()
    args, _ = mock_out.labels.return_value.inc.call_args
    assert args[0] > 0  # 估算 output tokens


def test_extract_model_name_handles_various_attrs():
    from app.infrastructure.llm_tracker import _extract_model_name

    llm_with_model_name = MagicMock(model_name="gpt-4o")
    assert _extract_model_name(llm_with_model_name) == "gpt-4o"

    llm_with_model = MagicMock(spec=[])  # 无 model_name 属性
    llm_with_model.model = "deepseek-chat"
    assert _extract_model_name(llm_with_model) == "deepseek-chat"

    plain = MagicMock(spec=[])
    assert _extract_model_name(plain) == "unknown"
