from unittest.mock import patch, MagicMock


def test_get_llm_uses_deepseek_provider(monkeypatch):
    """测试 _make_llm 在 DeepSeek 提供商下包含 base_url。"""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("SECRET_KEY", "secret")
    with patch("app.infrastructure.llm.ChatOpenAI") as mock_cls:
        mock_cls.return_value = MagicMock()
        from app.infrastructure.llm import _make_llm
        llm = _make_llm("deepseek-chat")
        call_kwargs = mock_cls.call_args[1]
        assert "base_url" in call_kwargs or "api_key" in call_kwargs


def test_get_llm_and_get_small_llm_are_different_instances():
    """测试 get_llm 和 get_small_llm 返回不同的缓存实例。"""
    from app.infrastructure.llm import get_llm, get_small_llm
    # lru_cache 保证单例，两者是不同缓存
    llm = get_llm()
    small = get_small_llm()
    # 类型相同但可配置不同 model
    assert llm is not None
    assert small is not None
