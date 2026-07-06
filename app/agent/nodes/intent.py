"""Intent recognition node: L1 keyword rules → 5 intents (consultation, recommendation, booking, complaint, complex)."""

import re
from app.agent.state import AgentState
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

# L1 规则：关键词 → 意图（覆盖约 70% 场景）
INTENT_RULES = {
    "booking": ["预约", "约", "挂号", "怎么预约", "来院"],
    "recommendation": ["推荐", "适合我", "哪个好", "选什么", "比较"],
    "complaint": ["投诉", "不满意", "差评", "退款", "问题"],
    "complex": ["区别", "对比", "副作用同时", "联合", "多种"],
}


def _rule_classify(text: str) -> str | None:
    """Classify text using L1 keyword rules. Returns intent name or None."""
    for intent, keywords in INTENT_RULES.items():
        if any(kw in text for kw in keywords):
            return intent
    return None


async def intent_node(state: AgentState) -> dict:
    """
    Intent recognition node: L1 rules priority, fallback to consultation.

    Args:
        state: AgentState containing messages from user

    Returns:
        dict with "intent" key and optional "node_errors" for failures
    """
    try:
        last_msg = state["messages"][-1].content if state["messages"] else ""
        intent = _rule_classify(last_msg) or "consultation"
        logger.info("intent_classified", intent=intent, session_id=state["session_id"])
        return {"intent": intent}
    except Exception as e:
        logger.warning("intent_node_failed", error=str(e))
        return {
            "intent": "consultation",
            "node_errors": state.get("node_errors", []) + [str(e)],
        }
