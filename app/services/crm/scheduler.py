from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

# 跟进策略决策表（rule-based，零 LLM 成本）
ACTION_RULES = [
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_high_value",
        "action": "immediate_call",
        "urgency": "high",
        "description": "高意向高价值客户，立即人工跟进",
    },
    {
        "condition": lambda score, cluster, _: score >= 70 and cluster == "high_intent_low_budget",
        "action": "recommend_entry_project",
        "urgency": "medium",
        "description": "高意向低预算，推荐分期或入门项目",
    },
    {
        "condition": lambda score, cluster, r: score < 70 and cluster == "low_intent_high_potential",
        "action": "content_nurture",
        "urgency": "low",
        "description": "低意向高潜力，发送内容培育",
    },
    {
        "condition": lambda score, cluster, _: cluster == "silent_churn_risk",
        "action": "reactivation_campaign",
        "urgency": "low",
        "description": "沉默流失风险，触发唤醒活动",
    },
]
DEFAULT_ACTION = {"action": "follow_up", "urgency": "low", "description": "常规跟进"}


class FollowupScheduler:
    def decide_action(
        self, lead_score: int, cluster: str, reflection: dict | None = None
    ) -> dict:
        """基于规则决定跟进动作，O(n)，无 LLM 调用。"""
        for rule in ACTION_RULES:
            try:
                if rule["condition"](lead_score, cluster, reflection):
                    logger.info("followup_action_decided", action=rule["action"], score=lead_score)
                    return {"action": rule["action"], "urgency": rule["urgency"]}
            except Exception:
                continue
        return DEFAULT_ACTION
