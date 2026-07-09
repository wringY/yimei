"""Integration tests for the yimei agent platform.

These tests require real infrastructure (MySQL/Redis/Milvus/Neo4j) and real LLM API.
They are skipped by default to avoid accidental API charges in CI.

Set RUN_INTEGRATION=1 to run them.
"""

import os
import pytest

# 默认跳过集成测试，避免 CI 意外产生 LLM API 费用
RUN_INTEGRATION = os.getenv("RUN_INTEGRATION", "0") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="集成测试需要真实基础设施和 LLM API，设置 RUN_INTEGRATION=1 运行",
)
