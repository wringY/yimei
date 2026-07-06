import os
import pytest


def test_settings_loads_defaults(monkeypatch):
    """Settings 能在测试环境下加载默认值。"""
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    from importlib import reload
    import app.config as cfg_module
    reload(cfg_module)
    from app.config import Settings
    s = Settings()
    assert s.llm_provider == "deepseek"
    assert s.mysql_port == 3306
    assert s.l3_daily_limit == 100


def test_mysql_dsn_format(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    from app.config import Settings
    s = Settings(
        mysql_user="u", mysql_password="p",
        mysql_host="h", mysql_port=3307, mysql_db="db"
    )
    assert s.mysql_dsn == "mysql+aiomysql://u:p@h:3307/db"


def test_valid_api_key_list_parsing(monkeypatch):
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    from app.config import Settings
    s = Settings(valid_api_keys="key1, key2, key3")
    assert s.valid_api_key_list == ["key1", "key2", "key3"]
