"""Agent tools for Tool Calling.

四个工具供 LLM 在生成回答时自主调用：
- search_tool: 主动检索知识库（GraphRAG）
- recommend_tool: 根据 inferred profile 推荐项目
- score_tool: 实时查询客户 Lead Score
- crm_tool: 创建 CRM 跟进记录
"""

from app.agent.tools.search_tool import search_tool
from app.agent.tools.recommend_tool import recommend_tool
from app.agent.tools.score_tool import score_tool
from app.agent.tools.crm_tool import crm_tool

ALL_TOOLS = [search_tool, recommend_tool, score_tool, crm_tool]

__all__ = ["search_tool", "recommend_tool", "score_tool", "crm_tool", "ALL_TOOLS"]
