"""LLM call tracker: wraps LLM invocations to log token usage and latency.

每次 LLM 调用自动：
1. 写入 MySQL llm_call_logs 表（持久化，便于成本核算与审计）
2. 上报 Prometheus counter/histogram（实时监控）

设计原则：追踪本身失败不影响主流程（catch + warning，不抛异常）。
"""

import time
from typing import Any

from app.infrastructure.monitoring import (
    get_logger,
    LLM_CALLS_TOTAL,
    LLM_INPUT_TOKENS_TOTAL,
    LLM_OUTPUT_TOKENS_TOTAL,
    LLM_LATENCY_MS,
)

logger = get_logger(__name__)


async def tracked_ainvoke(
    llm: Any,
    messages: list,
    *,
    node_name: str,
    session_id: str | None = None,
    customer_id: int | None = None,
    level: str = "default",
) -> Any:
    """带追踪的 LLM 同步式调用（ainvoke）。

    Args:
        llm: LangChain ChatOpenAI 实例
        messages: 消息列表
        node_name: 调用节点名（如 "generate" / "reasoning_l2" / "reasoning_l3"）
        session_id: 会话 ID（可选）
        customer_id: 客户 ID（可选）
        level: 推理级别标签（"l1" / "l2" / "l3" / "default"）

    Returns:
        LLM 响应（AIMessage）
    """
    model_name = _extract_model_name(llm)
    start = time.monotonic()
    response = None
    try:
        response = await llm.ainvoke(messages)
        return response
    finally:
        latency_ms = int((time.monotonic() - start) * 1000)
        input_tokens, output_tokens = _extract_token_usage(response, messages, model_name)
        _record(
            model_name=model_name,
            node_name=node_name,
            level=level,
            session_id=session_id,
            customer_id=customer_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )


async def tracked_astream(
    llm: Any,
    messages: list,
    *,
    node_name: str,
    session_id: str | None = None,
    customer_id: int | None = None,
    level: str = "default",
):
    """带追踪的 LLM 流式调用（astream）。

    token 用量基于流式 chunk 累积估算（流式响应通常无 usage 元数据）。
    yields 每个 chunk，调用结束后异步写入追踪记录。
    """
    model_name = _extract_model_name(llm)
    start = time.monotonic()
    output_chars = 0
    try:
        async for chunk in llm.astream(messages):
            if chunk.content:
                output_chars += len(chunk.content)
            yield chunk
    finally:
        latency_ms = int((time.monotonic() - start) * 1000)
        # 流式无精确 token 数，按 1 token ≈ 2 中文字符估算
        estimated_output_tokens = max(1, output_chars // 2)
        estimated_input_tokens = _estimate_input_tokens(messages)
        _record(
            model_name=model_name,
            node_name=node_name,
            level=level,
            session_id=session_id,
            customer_id=customer_id,
            input_tokens=estimated_input_tokens,
            output_tokens=estimated_output_tokens,
            latency_ms=latency_ms,
        )


def _extract_model_name(llm: Any) -> str:
    """从 LLM 实例提取模型名。"""
    name = getattr(llm, "model_name", None)
    if not isinstance(name, str):
        name = getattr(llm, "model", None)
    if not isinstance(name, str):
        return "unknown"
    return name


def _extract_token_usage(response: Any, messages: list, model_name: str) -> tuple[int, int]:
    """从 LLM 响应提取 token 用量；缺失时回退到估算。"""
    # LangChain ChatOpenAI 响应可能带 usage_metadata
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)
    response_metadata = getattr(response, "response_metadata", None)
    if isinstance(response_metadata, dict):
        token_usage = response_metadata.get("token_usage") or response_metadata.get("usage")
        if isinstance(token_usage, dict):
            return (
                int(token_usage.get("prompt_tokens", 0) or 0),
                int(token_usage.get("completion_tokens", 0) or 0),
            )
    # 回退估算
    return _estimate_input_tokens(messages), 0


def _estimate_input_tokens(messages: list) -> int:
    """粗略估算输入 token 数（1 token ≈ 2 中文字符 / 4 英文字符）。"""
    total_chars = 0
    for m in messages:
        content = getattr(m, "content", "") or ""
        total_chars += len(str(content))
    return max(1, total_chars // 3)


def _record(
    *,
    model_name: str,
    node_name: str,
    level: str,
    session_id: str | None,
    customer_id: int | None,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> None:
    """写入 DB + Prometheus。失败降级，不影响主流程。"""
    # 1. Prometheus 实时指标
    try:
        LLM_CALLS_TOTAL.labels(model=model_name, node_name=node_name, level=level).inc()
        LLM_INPUT_TOKENS_TOTAL.labels(model=model_name, node_name=node_name).inc(input_tokens)
        LLM_OUTPUT_TOKENS_TOTAL.labels(model=model_name, node_name=node_name).inc(output_tokens)
        LLM_LATENCY_MS.labels(model=model_name, node_name=node_name).observe(latency_ms)
    except Exception as e:
        logger.warning("prometheus_record_failed", error=str(e))

    # 2. MySQL 持久化（异步写，不阻塞）
    try:
        import asyncio
        asyncio.create_task(
            _persist_llm_log(
                model_name, node_name, session_id, customer_id,
                input_tokens, output_tokens, latency_ms,
            )
        )
    except Exception as e:
        logger.warning("llm_log_dispatch_failed", error=str(e))


async def _persist_llm_log(
    model: str,
    node_name: str,
    session_id: str | None,
    customer_id: int | None,
    input_tokens: int,
    output_tokens: int,
    latency_ms: int,
) -> None:
    """异步写入 llm_call_logs 表。使用独立 session 避免干扰主事务。"""
    try:
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.repositories.mysql.models import LlmCallLog

        async with AsyncSessionLocal() as db:
            log = LlmCallLog(
                session_id=session_id,
                customer_id=customer_id,
                node_name=node_name,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
            )
            db.add(log)
            await db.commit()
    except Exception as e:
        logger.warning("llm_log_persist_failed", model=model, node_name=node_name, error=str(e))
