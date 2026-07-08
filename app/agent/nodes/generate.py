"""Generate node: invokes LLM to produce final response."""

from langchain_core.messages import AIMessage, SystemMessage

from app.agent.state import AgentState
from app.infrastructure.llm import get_llm
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """你是一位专业的医美咨询顾问，具备丰富的医学美容知识。
请根据以下背景信息为客户提供个性化、专业的建议。
回答要温暖、专业，避免过度推销。如果不确定，请如实告知。"""


def _build_context_str(state: AgentState) -> str:
    parts = []
    if state.get("memory_context"):
        mem_str = state["memory_context"].to_prompt_str()
        if mem_str:
            parts.append(f"客户记忆背景：\n{mem_str}")
    if state.get("retrieval_results"):
        docs = state["retrieval_results"][:5]
        doc_str = "\n".join(f"- {d.get('content', '')}" for d in docs)
        parts.append(f"相关知识：\n{doc_str}")
    if state.get("reflection_output") and state.get("reflection_level", 1) >= 2:
        parts.append(f"认知洞察：{state['reflection_output'].get('raw', '')}")
    return "\n\n".join(parts)


async def generate_node(state: AgentState) -> dict:
    """生成回答（非流式存储，SSE 流式在 API 层处理）。"""
    try:
        from app.infrastructure.llm_tracker import tracked_ainvoke
        llm = get_llm()
        context_str = _build_context_str(state)
        system_msg = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\n{context_str}" if context_str else SYSTEM_PROMPT
        )
        messages = [system_msg] + list(state["messages"])

        response = await tracked_ainvoke(
            llm, messages,
            node_name="generate",
            session_id=state.get("session_id"),
            customer_id=state.get("customer_id"),
            level="default",
        )
        token_content = response.content
        logger.info("generate_done", session_id=state["session_id"], chars=len(token_content))
        return {
            "messages": [AIMessage(content=token_content)],
            "generated_tokens": [token_content],
        }
    except Exception as e:
        fallback = "抱歉，我暂时无法回答您的问题，请稍后再试。"
        logger.warning("generate_node_failed", error=str(e))
        return {
            "messages": [AIMessage(content=fallback)],
            "generated_tokens": [fallback],
            "node_errors": state.get("node_errors", []) + [str(e)],
        }


async def stream_generate(state: AgentState):
    """真实流式生成：逐 token yield 字符串，同时累积完整内容。

    支持 Tool Calling：LLM 可自主调用 search/recommend/score/crm 工具。
    流程：绑定工具 → 流式生成 → 若有 tool_calls 则执行工具 → 再次流式生成最终回答。

    用于 SSE 接口，首字延迟 ≈ LLM 首个 chunk 到达时间（而非完整响应时间）。
    出错时 yield 兜底文本。

    Yields:
        str: 每个 token chunk
    """
    try:
        from app.agent.tools import ALL_TOOLS
        from app.infrastructure.llm_tracker import tracked_astream

        llm = get_llm()
        llm_with_tools = llm.bind_tools(ALL_TOOLS) if ALL_TOOLS else llm
        context_str = _build_context_str(state)
        system_msg = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\n{context_str}" if context_str else SYSTEM_PROMPT
        )
        messages = [system_msg] + list(state["messages"])

        # 第一轮流式：可能产生文本或 tool_calls
        tool_calls = []
        collected_content = ""
        async for chunk in tracked_astream(
            llm_with_tools, messages,
            node_name="generate_stream",
            session_id=state.get("session_id"),
            customer_id=state.get("customer_id"),
            level="default",
        ):
            if chunk.content:
                collected_content += chunk.content
                yield chunk.content
            if chunk.tool_call_chunks:
                for tc in chunk.tool_call_chunks:
                    if tc.get("name"):
                        tool_calls.append(tc)

        # 若 LLM 决定调用工具，执行后再次流式生成最终回答
        if tool_calls:
            from langchain_core.messages import AIMessage, ToolMessage

            # 把工具调用结果加入消息
            full_messages = list(messages) + [
                AIMessage(content=collected_content, tool_calls=_merge_tool_calls(tool_calls))
            ]
            for tc in _merge_tool_calls(tool_calls):
                tool_result = await _execute_tool(tc["name"], tc["args"], state)
                full_messages.append(
                    ToolMessage(content=tool_result, tool_call_id=tc.get("id", ""))
                )

            # 第二轮流式：基于工具结果生成最终回答
            async for chunk in tracked_astream(
                llm, full_messages,
                node_name="generate_stream_final",
                session_id=state.get("session_id"),
                customer_id=state.get("customer_id"),
                level="default",
            ):
                if chunk.content:
                    yield chunk.content
    except Exception as e:
        logger.warning("stream_generate_failed", error=str(e))
        yield "抱歉，我暂时无法回答您的问题，请稍后再试。"


def _merge_tool_calls(chunks: list[dict]) -> list[dict]:
    """合并流式的 tool_call_chunks 为完整 tool_calls 列表。"""
    merged = {}
    for c in chunks:
        name = c.get("name")
        idx = c.get("index", 0)
        if idx not in merged:
            merged[idx] = {"name": name, "args": "", "id": c.get("id", "")}
        if c.get("args"):
            merged[idx]["args"] += c["args"]
    import json

    result = []
    for v in merged.values():
        try:
            v["args"] = json.loads(v["args"]) if v["args"] else {}
        except json.JSONDecodeError:
            v["args"] = {}
        result.append(v)
    return result


async def _execute_tool(name: str, args: dict, state: AgentState) -> str:
    """根据工具名执行对应工具，返回结果字符串。"""
    try:
        from app.agent.tools import search_tool, recommend_tool, score_tool, crm_tool

        tool_map = {
            "search_tool": search_tool,
            "recommend_tool": recommend_tool,
            "score_tool": score_tool,
            "crm_tool": crm_tool,
        }
        tool = tool_map.get(name)
        if not tool:
            return f"未知工具: {name}"

        # 注入 customer_id（若工具需要但未提供）
        if name in ("recommend_tool", "score_tool", "crm_tool"):
            args.setdefault("customer_id", state.get("customer_id") or 0)

        result = await tool.ainvoke(args)
        logger.info("tool_executed", name=name, args_keys=list(args.keys()))
        return result
    except Exception as e:
        logger.warning("tool_execute_failed", name=name, error=str(e))
        return f"工具 {name} 执行失败"
