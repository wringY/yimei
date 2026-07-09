"""E2E tests: full system tests via HTTP API with real infrastructure.

与 integration 测试的区别：E2E 通过真实 HTTP 请求测试完整链路
（nginx → FastAPI → Agent → DB），模拟真实客户端行为。
"""
import os
import pytest

RUN_E2E = os.getenv("RUN_E2E", "0") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_E2E,
    reason="E2E 测试需要完整服务栈运行，设置 RUN_E2E=1 运行",
)
