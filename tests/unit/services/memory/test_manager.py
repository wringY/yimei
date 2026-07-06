from app.services.memory.manager import MemoryContext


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
