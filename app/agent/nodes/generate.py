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
        llm = get_llm()
        context_str = _build_context_str(state)
        system_msg = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\n{context_str}" if context_str else SYSTEM_PROMPT
        )
        messages = [system_msg] + list(state["messages"])

        response = await llm.ainvoke(messages)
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
