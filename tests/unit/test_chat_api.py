"""Unit tests for SSE chat stream API."""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport


@pytest.mark.asyncio
async def test_chat_stream_requires_auth(mock_all_infra):
    """无 JWT 应返回 401。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/chat/stream", params={"message": "你好"})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_chat_stream_returns_sse_format(mock_all_infra):
    """SSE 响应应为 text/event-stream，含 token 和 [DONE]。"""
    from app.main import app

    # mock 所有节点 + LLM 流式
    async def fake_stream(state):
        for token in ["你好", "，", "请问"]:
            yield token

    with (
        patch("app.api.v1.chat.intent_node", new_callable=AsyncMock) as mock_intent,
        patch("app.api.v1.chat.query_rewrite_node", new_callable=AsyncMock) as mock_rewrite,
        patch("app.api.v1.chat.memory_load_node", new_callable=AsyncMock) as mock_mem,
        patch("app.api.v1.chat.retrieval_node", new_callable=AsyncMock) as mock_ret,
        patch("app.api.v1.chat.reasoning_node", new_callable=AsyncMock) as mock_reason,
        patch("app.api.v1.chat.stream_generate", fake_stream),
        patch("app.api.v1.chat.profile_update_node", new_callable=AsyncMock) as mock_profile,
        patch("app.repositories.mysql.base.AsyncSessionLocal") as mock_session_cls,
        patch("app.services.memory.manager.build_memory_manager", new_callable=AsyncMock),
    ):
        mock_intent.return_value = {"intent": "consultation"}
        mock_rewrite.return_value = {"rewritten_query": "你好"}
        mock_mem.return_value = {"memory_context": None, "lead_score": 0.0}
        mock_ret.return_value = {"retrieval_results": []}
        mock_reason.return_value = {"reflection_level": 1, "reflection_output": {}}
        mock_profile.return_value = {}

        mock_db = AsyncMock()
        mock_session_cls.return_value.__aenter__ = AsyncMock(return_value=mock_db)
        mock_session_cls.return_value.__aexit__ = AsyncMock(return_value=None)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            login = await client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "admin123"},
            )
            token = login.json()["access_token"]
            resp = await client.get(
                "/api/v1/chat/stream",
                params={"message": "你好", "customer_id": 1},
                headers={"Authorization": f"Bearer {token}"},
            )

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    body = resp.text
    assert "data: " in body
    assert "[DONE]" in body
    # 验证 token 出现在 SSE 数据中
    assert "你好" in body


@pytest.mark.asyncio
async def test_chat_stream_message_too_long_rejected(mock_all_infra):
    """超长 message 应被拒绝（422）。"""
    from app.main import app
    long_message = "测" * 5001  # 超过 5000 字符限制

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123"},
        )
        token = login.json()["access_token"]
        resp = await client.get(
            "/api/v1/chat/stream",
            params={"message": long_message},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 422
