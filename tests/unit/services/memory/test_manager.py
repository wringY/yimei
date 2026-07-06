import pytest
from unittest.mock import AsyncMock, MagicMock

from app.services.memory.manager import MemoryContext, MemoryManager, score_importance


def test_memory_context_defaults_are_empty():
    ctx = MemoryContext()
    assert ctx.episodic == []
    assert ctx.semantic == []
    assert ctx.procedural == {}
    assert ctx.factual == {}


def test_to_prompt_str_includes_factual():
    ctx = MemoryContext(factual={"name": "张三", "age": 30})
    prompt = ctx.to_prompt_str()
    assert "张三" in prompt


def test_to_prompt_str_limits_episodic_to_5():
    ctx = MemoryContext(
        episodic=[{"content": f"事件{i}"} for i in range(10)]
    )
    prompt = ctx.to_prompt_str()
    assert "事件0" in prompt
    assert "事件9" not in prompt  # 只取前5条


def test_to_prompt_str_empty_context_returns_empty_string():
    ctx = MemoryContext()
    assert ctx.to_prompt_str() == ""


# ---------------------------------------------------------------------------
# score_importance 测试
# ---------------------------------------------------------------------------

def test_score_importance_baseline_no_keywords():
    """无关键词时基础分 0.3。"""
    score = score_importance("今天天气真好")
    assert score == 0.3


def test_score_importance_high_for_price_inquiry():
    """含多个高权重词时分数 >= 0.5。"""
    score = score_importance("这个玻尿酸多少钱？效果能持续多久？")
    assert score >= 0.5


def test_score_importance_low_for_greeting():
    """普通问候分数 < 0.5。"""
    score = score_importance("你好，我想了解一下")
    assert score < 0.5


def test_score_importance_caps_at_1():
    """大量关键词命中后分数上限为 1.0。"""
    content = "预约手术价格过敏禁忌副作用恢复期多少钱效果持续不适合想做决定"
    score = score_importance(content)
    assert score == 1.0


def test_score_importance_single_keyword():
    """命中单个关键词时分数为 0.4。"""
    score = score_importance("我想预约一下")
    assert score == pytest.approx(0.4, abs=1e-9)


# ---------------------------------------------------------------------------
# MemoryManager 测试
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_memory_manager_load_returns_context():
    """load() 并行调用四类服务并返回 MemoryContext。"""
    mock_episodic = AsyncMock()
    mock_episodic.load_recent.return_value = [{"content": "上次问了玻尿酸"}]

    mock_semantic = MagicMock()
    mock_semantic.search.return_value = [{"content": "偏好微创项目", "distance": 0.9}]

    mock_procedural = AsyncMock()
    mock_procedural.get_all.return_value = {"price_inquiry_count": 3}

    mock_factual = AsyncMock()
    mock_factual.get.return_value = {"name": "张三", "age": 30}

    manager = MemoryManager(mock_episodic, mock_semantic, mock_procedural, mock_factual)
    ctx = await manager.load(customer_id=1, session_id="sess1", query="玻尿酸")

    assert isinstance(ctx, MemoryContext)
    assert ctx.episodic[0]["content"] == "上次问了玻尿酸"
    assert ctx.factual["name"] == "张三"
    assert ctx.procedural["price_inquiry_count"] == 3


@pytest.mark.asyncio
async def test_memory_manager_load_calls_all_four_services():
    """确认 load() 调用了四个服务方法各一次。"""
    mock_episodic = AsyncMock()
    mock_episodic.load_recent.return_value = []

    mock_semantic = MagicMock()
    mock_semantic.search.return_value = []

    mock_procedural = AsyncMock()
    mock_procedural.get_all.return_value = {}

    mock_factual = AsyncMock()
    mock_factual.get.return_value = {}

    manager = MemoryManager(mock_episodic, mock_semantic, mock_procedural, mock_factual)
    await manager.load(customer_id=99, session_id="s", query="q")

    mock_episodic.load_recent.assert_called_once_with(99, limit=10)
    mock_semantic.search.assert_called_once_with(99, "q", top_k=5)
    mock_procedural.get_all.assert_called_once_with(99)
    mock_factual.get.assert_called_once_with(99)


@pytest.mark.asyncio
async def test_save_episodic_auto_scores_importance():
    """importance=None 时自动调用 score_importance，不低于 0.3。"""
    mock_episodic = AsyncMock()
    mock_episodic.save.return_value = True

    manager = MemoryManager(mock_episodic, MagicMock(), AsyncMock(), AsyncMock())
    result = await manager.save_episodic(
        customer_id=1, session_id="sess", content="想预约手术"
    )

    assert result is True
    call_args = mock_episodic.save.call_args
    importance_passed = call_args[0][3] if len(call_args[0]) > 3 else call_args[1].get("importance")
    assert importance_passed is not None
    assert importance_passed >= 0.3


@pytest.mark.asyncio
async def test_save_episodic_respects_explicit_importance():
    """显式传入 importance 时不重新计算。"""
    mock_episodic = AsyncMock()
    mock_episodic.save.return_value = True

    manager = MemoryManager(mock_episodic, MagicMock(), AsyncMock(), AsyncMock())
    await manager.save_episodic(
        customer_id=1, session_id="sess", content="任意内容", importance=0.9
    )

    call_args = mock_episodic.save.call_args
    importance_passed = call_args[0][3] if len(call_args[0]) > 3 else call_args[1].get("importance")
    assert importance_passed == 0.9


@pytest.mark.asyncio
async def test_save_semantic_auto_scores_importance():
    """save_semantic importance=None 时自动评分。"""
    mock_semantic = MagicMock()
    mock_semantic.save.return_value = True

    manager = MemoryManager(AsyncMock(), mock_semantic, AsyncMock(), AsyncMock())
    result = await manager.save_semantic(customer_id=2, content="偏好微创，预算充足")

    assert result is True
    call_args = mock_semantic.save.call_args
    importance_passed = call_args[0][2] if len(call_args[0]) > 2 else call_args[1].get("importance")
    assert importance_passed is not None
    assert importance_passed >= 0.3


@pytest.mark.asyncio
async def test_save_semantic_respects_explicit_importance():
    """save_semantic 显式传入 importance 不重新计算。"""
    mock_semantic = MagicMock()
    mock_semantic.save.return_value = False

    manager = MemoryManager(AsyncMock(), mock_semantic, AsyncMock(), AsyncMock())
    result = await manager.save_semantic(customer_id=2, content="内容", importance=0.1)

    assert result is False
    call_args = mock_semantic.save.call_args
    importance_passed = call_args[0][2] if len(call_args[0]) > 2 else call_args[1].get("importance")
    assert importance_passed == 0.1
