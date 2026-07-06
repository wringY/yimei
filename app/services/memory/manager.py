from dataclasses import dataclass, field
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

IMPORTANCE_THRESHOLD = 0.3
EPISODIC_TTL_DAYS = 90
EPISODIC_COMPRESS_THRESHOLD = 50


@dataclass
class MemoryContext:
    """跨节点传递的记忆上下文，注入 AgentState。"""
    episodic: list[dict] = field(default_factory=list)    # 近期对话事件
    semantic: list[dict] = field(default_factory=list)    # 相关知识/偏好摘要
    procedural: dict = field(default_factory=dict)         # 行为模式计数
    factual: dict = field(default_factory=dict)            # 客观事实（姓名/过敏史等）

    def to_prompt_str(self) -> str:
        parts = []
        if self.factual:
            parts.append(f"【客户信息】{self.factual}")
        if self.episodic:
            recent = self.episodic[:5]
            parts.append("【近期对话记录】" + "; ".join(e.get("content", "") for e in recent))
        if self.semantic:
            parts.append("【偏好摘要】" + "; ".join(s.get("content", "") for s in self.semantic[:3]))
        if self.procedural:
            parts.append(f"【行为模式】{self.procedural}")
        return "\n".join(parts)
