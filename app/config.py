from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_env: Literal["development", "production", "test"] = "development"
    secret_key: str
    api_key_header: str = "X-API-Key"
    valid_api_keys: str = ""  # 逗号分隔

    # LLM
    llm_provider: Literal["openai", "deepseek"] = "deepseek"
    llm_model: str = "deepseek-chat"
    llm_small_model: str = "deepseek-chat"
    embed_model: str = "text-embedding-3-small"
    openai_api_key: str = ""
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"

    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "yimei"
    mysql_password: str = "yimei_password"
    mysql_db: str = "yimei_db"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "yimei_neo4j_password"

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # L3 Gate
    l3_daily_limit: int = 100
    l3_lead_score_min: int = 70
    l3_min_turns: int = 3

    @property
    def mysql_dsn(self) -> str:
        return (
            f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_db}"
        )

    @property
    def valid_api_key_list(self) -> list[str]:
        return [k.strip() for k in self.valid_api_keys.split(",") if k.strip()]


settings = Settings()
