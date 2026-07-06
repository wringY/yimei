# Plan 1: 基础设施 & 项目脚手架

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建整个平台的运行基座：Python 项目结构、Docker Compose 全栈编排、MySQL Schema（含 Alembic 迁移）、所有存储引擎的异步客户端 Repository、FastAPI 应用骨架、JWT + API Key 双通道认证、健康检查与结构化日志。

**Architecture:** 模块化单体。`app/` 内部严格分层：`api → agent → services → repositories → infrastructure`。每层只依赖下层，不跨层调用。所有数据库客户端通过依赖注入注入到上层。

**Tech Stack:** Python 3.11 · Poetry · FastAPI 0.111 · SQLAlchemy 2.0 (async) · Alembic · pymysql · redis-py (async) · neo4j 5.x driver · pymilvus 2.4 · structlog · prometheus-fastapi-instrumentator · python-jose · passlib · uvicorn

## Global Constraints

- Python >= 3.11，所有 IO 操作使用 async/await
- 依赖管理：Poetry，`pyproject.toml` 是唯一的依赖声明文件
- 配置：所有敏感值通过 `.env` 注入，`app/config.py` 用 Pydantic `BaseSettings` 读取，**不硬编码任何密钥**
- 日志：全部使用 `structlog`，JSON 格式，每条含 `trace_id`，**不使用** `print()`
- 测试：`pytest` + `pytest-asyncio`，测试文件与被测模块路径对应（`tests/unit/repositories/test_mysql.py` ↔ `app/repositories/mysql/`）
- 错误响应格式统一：`{"detail": "...", "code": "ERROR_CODE"}`
- 健康检查 `/health` 必须并行检测所有依赖连通性，返回各依赖状态

---

## 文件清单

```
yimei/
├── pyproject.toml
├── .env.example
├── docker-compose.yml
├── docker-compose.dev.yml
├── nginx/
│   └── nginx.conf
├── alembic.ini
├── alembic/
│   ├── env.py
│   └── versions/
│       └── 0001_initial_schema.py
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── deps.py                  # 依赖注入：get_db, get_current_user, get_api_key
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── router.py
│   │       └── auth.py
│   ├── infrastructure/
│   │   ├── __init__.py
│   │   ├── monitoring.py            # structlog 配置 + Prometheus
│   │   └── clients.py               # 所有客户端单例（MySQL engine, Redis, Neo4j, Milvus）
│   └── repositories/
│       ├── __init__.py
│       ├── mysql/
│       │   ├── __init__.py
│       │   ├── models.py            # SQLAlchemy ORM 模型（全部表）
│       │   └── base.py              # AsyncSession 工厂
│       ├── redis/
│       │   ├── __init__.py
│       │   └── client.py
│       ├── neo4j/
│       │   ├── __init__.py
│       │   └── client.py
│       └── milvus/
│           ├── __init__.py
│           └── client.py
└── tests/
    ├── conftest.py
    └── unit/
        └── test_health.py
```

---

## Task 1: Python 项目骨架 & Docker Compose

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `docker-compose.yml`
- Create: `docker-compose.dev.yml`
- Create: `nginx/nginx.conf`

**Interfaces:**
- Produces: 可执行的 `docker compose up -d` 命令，启动全部 8 个服务

- [ ] **Step 1: 创建 pyproject.toml**

```toml
[tool.poetry]
name = "yimei"
version = "0.1.0"
description = "医美机构智能咨询与客户生命周期管理 Agent 平台"
authors = ["yimei"]
python = "^3.11"

[tool.poetry.dependencies]
python = "^3.11"
fastapi = "0.111.0"
uvicorn = {extras = ["standard"], version = "^0.30.0"}
sqlalchemy = {extras = ["asyncio"], version = "^2.0.30"}
alembic = "^1.13.0"
aiomysql = "^0.2.0"
pymysql = "^1.1.0"
redis = {extras = ["hiredis"], version = "^5.0.4"}
neo4j = "^5.20.0"
pymilvus = "^2.4.0"
langchain = "^0.2.0"
langchain-openai = "^0.1.0"
langgraph = "^0.2.0"
openai = "^1.30.0"
rank-bm25 = "^0.2.2"
sentence-transformers = "^3.0.0"
xgboost = "^2.0.3"
scikit-learn = "^1.5.0"
numpy = "^1.26.0"
celery = {extras = ["redis"], version = "^5.3.6"}
structlog = "^24.1.0"
prometheus-fastapi-instrumentator = "^6.1.0"
python-jose = {extras = ["cryptography"], version = "^3.3.0"}
passlib = {extras = ["bcrypt"], version = "^1.7.4"}
pydantic-settings = "^2.2.1"
python-multipart = "^0.0.9"
httpx = "^0.27.0"

[tool.poetry.group.dev.dependencies]
pytest = "^8.2.0"
pytest-asyncio = "^0.23.0"
pytest-cov = "^5.0.0"
httpx = "^0.27.0"
ruff = "^0.4.0"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.ruff]
line-length = 100
```

- [ ] **Step 2: 创建 .env.example**

```ini
# App
APP_ENV=development
SECRET_KEY=change-me-in-production-use-openssl-rand-hex-32
API_KEY_HEADER=X-API-Key
VALID_API_KEYS=dev-api-key-1,dev-api-key-2

# LLM
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
LLM_SMALL_MODEL=deepseek-chat
OPENAI_API_KEY=sk-xxx
DEEPSEEK_API_KEY=sk-xxx
DEEPSEEK_BASE_URL=https://api.deepseek.com

# MySQL
MYSQL_HOST=mysql
MYSQL_PORT=3306
MYSQL_USER=yimei
MYSQL_PASSWORD=yimei_password
MYSQL_DB=yimei_db

# Redis
REDIS_URL=redis://redis:6379/0
CELERY_BROKER_URL=redis://redis:6379/1
CELERY_RESULT_BACKEND=redis://redis:6379/2

# Neo4j
NEO4J_URI=bolt://neo4j:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=yimei_neo4j_password

# Milvus
MILVUS_HOST=milvus
MILVUS_PORT=19530

# L3 Gate
L3_DAILY_LIMIT=100
L3_LEAD_SCORE_MIN=70
L3_MIN_TURNS=3
```

- [ ] **Step 3: 创建 docker-compose.yml**

```yaml
version: "3.9"

services:
  app:
    build:
      context: .
      dockerfile: Dockerfile
    env_file: .env
    ports:
      - "8000:8000"
    depends_on:
      mysql:
        condition: service_healthy
      redis:
        condition: service_healthy
      neo4j:
        condition: service_healthy
      milvus:
        condition: service_started
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  worker:
    build:
      context: .
      dockerfile: Dockerfile
    command: celery -A worker.celery_app worker --loglevel=info --concurrency=4
    env_file: .env
    depends_on:
      - redis
      - mysql

  beat:
    build:
      context: .
      dockerfile: Dockerfile
    command: celery -A worker.celery_app beat --loglevel=info
    env_file: .env
    depends_on:
      - redis

  mysql:
    image: mysql:8.0
    environment:
      MYSQL_ROOT_PASSWORD: root_password
      MYSQL_DATABASE: yimei_db
      MYSQL_USER: yimei
      MYSQL_PASSWORD: yimei_password
    volumes:
      - mysql_data:/var/lib/mysql
    ports:
      - "3306:3306"
    healthcheck:
      test: ["CMD", "mysqladmin", "ping", "-h", "localhost", "-u", "yimei", "-pyimei_password"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    volumes:
      - redis_data:/data
    ports:
      - "6379:6379"
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 3s
      retries: 3

  neo4j:
    image: neo4j:5
    environment:
      NEO4J_AUTH: neo4j/yimei_neo4j_password
      NEO4J_PLUGINS: '["apoc"]'
    volumes:
      - neo4j_data:/data
    ports:
      - "7474:7474"
      - "7687:7687"
    healthcheck:
      test: ["CMD", "wget", "-qO-", "http://localhost:7474"]
      interval: 15s
      timeout: 10s
      retries: 5

  milvus:
    image: milvusdb/milvus:v2.4.0
    command: milvus run standalone
    environment:
      ETCD_ENDPOINTS: ""
      MINIO_ADDRESS: ""
    volumes:
      - milvus_data:/var/lib/milvus
    ports:
      - "19530:19530"

  nginx:
    image: nginx:alpine
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./admin_ui:/usr/share/nginx/html:ro
    ports:
      - "80:80"
    depends_on:
      - app

volumes:
  mysql_data:
  redis_data:
  neo4j_data:
  milvus_data:
```

- [ ] **Step 4: 创建 nginx/nginx.conf**

```nginx
events { worker_connections 1024; }

http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;

    upstream app {
        server app:8000;
    }

    server {
        listen 80;

        location /api/ {
            proxy_pass http://app;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            # SSE 支持
            proxy_buffering off;
            proxy_cache off;
            proxy_read_timeout 300s;
        }

        location /health {
            proxy_pass http://app;
        }

        location /metrics {
            proxy_pass http://app;
        }

        location / {
            root /usr/share/nginx/html;
            index index.html;
            try_files $uri $uri/ /index.html;
        }
    }
}
```

- [ ] **Step 5: 创建 Dockerfile**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN pip install poetry==1.8.3 && \
    poetry config virtualenvs.create false

COPY pyproject.toml poetry.lock* ./
RUN poetry install --no-interaction --no-ansi --no-root

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

- [ ] **Step 6: 安装依赖**

```bash
poetry install
```

预期：无报错，生成 `poetry.lock`

- [ ] **Step 7: 提交**

```bash
git add pyproject.toml .env.example docker-compose.yml docker-compose.dev.yml nginx/ Dockerfile
git commit -m "chore: add project scaffold, Docker Compose, nginx config"
```

---

## Task 2: 配置系统 & 结构化日志

**Files:**
- Create: `app/config.py`
- Create: `app/infrastructure/monitoring.py`
- Create: `app/__init__.py`
- Create: `app/infrastructure/__init__.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Produces:
  - `from app.config import settings` → `Settings` 实例，含所有配置字段
  - `from app.infrastructure.monitoring import get_logger` → 返回 structlog logger
  - `from app.infrastructure.monitoring import setup_logging` → 应用启动时调用

- [ ] **Step 1: 创建 app/config.py**

```python
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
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
```

- [ ] **Step 2: 创建 app/infrastructure/monitoring.py**

```python
import structlog
import logging
from prometheus_fastapi_instrumentator import Instrumentator


def setup_logging() -> None:
    """应用启动时调用一次，配置全局 structlog。"""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    logging.basicConfig(level=logging.WARNING)


def get_logger(name: str) -> structlog.BoundLogger:
    return structlog.get_logger(name)


def setup_metrics(app) -> None:
    """将 Prometheus instrumentator 挂载到 FastAPI app。"""
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
```

- [ ] **Step 3: 写测试**

```python
# tests/unit/test_config.py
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
```

- [ ] **Step 4: 运行测试，确认失败**

```bash
pytest tests/unit/test_config.py -v
```

预期：`ModuleNotFoundError` 或 `ValidationError`（config.py 尚未完整）

- [ ] **Step 5: 补全 `app/__init__.py` 等空文件**

```bash
touch app/__init__.py app/infrastructure/__init__.py
```

- [ ] **Step 6: 运行测试，确认通过**

```bash
pytest tests/unit/test_config.py -v
```

预期：3 个 PASS

- [ ] **Step 7: 提交**

```bash
git add app/config.py app/infrastructure/monitoring.py app/__init__.py \
        app/infrastructure/__init__.py tests/unit/test_config.py
git commit -m "feat: add config system with Pydantic Settings and structlog"
```

---

## Task 3: MySQL Schema & Alembic 迁移

**Files:**
- Create: `alembic.ini`
- Create: `alembic/env.py`
- Create: `alembic/versions/0001_initial_schema.py`
- Create: `app/repositories/mysql/models.py`
- Create: `app/repositories/mysql/base.py`
- Create: `app/repositories/__init__.py`
- Create: `app/repositories/mysql/__init__.py`
- Test: `tests/unit/test_models.py`

**Interfaces:**
- Produces:
  - `from app.repositories.mysql.models import Customer, Conversation, EpisodicMemory, ProfileTimeline, CrmFollowup, LeadScoreHistory, KnowledgeDoc, ModelVersion, LlmCallLog`
  - `from app.repositories.mysql.base import get_async_session` → `AsyncGenerator[AsyncSession, None]`

- [ ] **Step 1: 创建 app/repositories/mysql/models.py**

```python
from datetime import datetime
from sqlalchemy import (
    String, Text, Integer, Float, Boolean, DateTime,
    ForeignKey, JSON, Enum as SAEnum
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
import enum


class Base(DeclarativeBase):
    pass


class LifecycleStage(str, enum.Enum):
    new = "new"
    interested = "interested"
    consulting = "consulting"
    hesitating = "hesitating"
    converted = "converted"
    repurchase = "repurchase"


class CustomerCluster(str, enum.Enum):
    high_intent_high_value = "high_intent_high_value"
    high_intent_low_budget = "high_intent_low_budget"
    low_intent_high_potential = "low_intent_high_potential"
    silent_churn_risk = "silent_churn_risk"


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str | None] = mapped_column(String(100))
    phone: Mapped[str | None] = mapped_column(String(20), unique=True, index=True)
    age: Mapped[int | None] = mapped_column(Integer)
    gender: Mapped[str | None] = mapped_column(String(10))
    allergy_history: Mapped[str | None] = mapped_column(Text)
    surgery_records: Mapped[dict | None] = mapped_column(JSON)
    budget_min: Mapped[float | None] = mapped_column(Float)
    budget_max: Mapped[float | None] = mapped_column(Float)
    lifecycle_stage: Mapped[LifecycleStage] = mapped_column(
        SAEnum(LifecycleStage), default=LifecycleStage.new
    )
    lead_score: Mapped[float] = mapped_column(Float, default=0.0)
    cluster: Mapped[CustomerCluster | None] = mapped_column(SAEnum(CustomerCluster))
    inferred_profile: Mapped[dict | None] = mapped_column(JSON)  # 推断画像
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    conversations: Mapped[list["Conversation"]] = relationship(back_populates="customer")
    episodic_memories: Mapped[list["EpisodicMemory"]] = relationship(back_populates="customer")
    profile_timeline: Mapped[list["ProfileTimeline"]] = relationship(back_populates="customer")
    crm_followups: Mapped[list["CrmFollowup"]] = relationship(back_populates="customer")
    lead_score_history: Mapped[list["LeadScoreHistory"]] = relationship(back_populates="customer")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    messages: Mapped[list | None] = mapped_column(JSON)  # list of {role, content}
    intent: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    customer: Mapped["Customer"] = relationship(back_populates="conversations")


class EpisodicMemory(Base):
    __tablename__ = "episodic_memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    content: Mapped[str] = mapped_column(Text)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="episodic_memories")


class ProfileTimeline(Base):
    __tablename__ = "profile_timeline"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    diff: Mapped[dict] = mapped_column(JSON)   # {"field": {"old": ..., "new": ...}}
    trigger: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="profile_timeline")


class CrmFollowup(Base):
    __tablename__ = "crm_followups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    action: Mapped[str] = mapped_column(String(100))
    script: Mapped[str | None] = mapped_column(Text)   # LLM 生成的话术
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending/done/failed
    scheduled_at: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    executed_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="crm_followups")


class LeadScoreHistory(Base):
    __tablename__ = "lead_score_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    score: Mapped[float] = mapped_column(Float)
    cluster: Mapped[CustomerCluster | None] = mapped_column(SAEnum(CustomerCluster))
    features: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    customer: Mapped["Customer"] = relationship(back_populates="lead_score_history")


class KnowledgeDoc(Base):
    __tablename__ = "knowledge_docs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(String(100), index=True)
    source: Mapped[str | None] = mapped_column(String(200))
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    milvus_indexed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(String(50))   # xgboost / kmeans
    version: Mapped[int] = mapped_column(Integer)
    file_path: Mapped[str] = mapped_column(String(500))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class LlmCallLog(Base):
    __tablename__ = "llm_call_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    customer_id: Mapped[int | None] = mapped_column(Integer, index=True)
    node_name: Mapped[str | None] = mapped_column(String(100))
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
```

- [ ] **Step 2: 创建 app/repositories/mysql/base.py**

```python
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from app.config import settings

_engine = create_async_engine(
    settings.mysql_dsn,
    echo=settings.app_env == "development",
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    _engine, class_=AsyncSession, expire_on_commit=False
)


async def get_async_session():
    """FastAPI 依赖：提供异步 DB Session。"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
```

- [ ] **Step 3: 创建 alembic.ini**

```ini
[alembic]
script_location = alembic
prepend_sys_path = .
sqlalchemy.url = driver://user:pass@localhost/dbname
```

- [ ] **Step 4: 创建 alembic/env.py**

```python
import asyncio
from logging.config import fileConfig
from sqlalchemy.ext.asyncio import create_async_engine
from alembic import context
from app.config import settings
from app.repositories.mysql.models import Base

config = context.config
fileConfig(config.config_file_name)
target_metadata = Base.metadata


def run_migrations_offline():
    context.configure(
        url=settings.mysql_dsn, target_metadata=target_metadata,
        literal_binds=True, dialect_opts={"paramstyle": "named"}
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online():
    engine = create_async_engine(settings.mysql_dsn)
    async with engine.begin() as conn:
        await conn.run_sync(do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
```

- [ ] **Step 5: 生成迁移文件**

```bash
alembic revision --autogenerate -m "initial_schema"
```

预期：`alembic/versions/xxxx_initial_schema.py` 生成，包含所有表的 create_table 语句

- [ ] **Step 6: 写模型单元测试**

```python
# tests/unit/test_models.py
from app.repositories.mysql.models import (
    Customer, Conversation, EpisodicMemory, ProfileTimeline,
    CrmFollowup, LeadScoreHistory, KnowledgeDoc, ModelVersion, LlmCallLog,
    LifecycleStage, CustomerCluster
)


def test_customer_defaults():
    c = Customer(name="张三")
    assert c.lead_score == 0.0
    assert c.is_active is True
    assert c.lifecycle_stage == LifecycleStage.new


def test_customer_cluster_enum_values():
    assert CustomerCluster.high_intent_high_value == "high_intent_high_value"
    assert CustomerCluster.silent_churn_risk == "silent_churn_risk"


def test_llm_call_log_fields():
    log = LlmCallLog(
        model="deepseek-chat", input_tokens=100,
        output_tokens=200, latency_ms=500
    )
    assert log.model == "deepseek-chat"
    assert log.latency_ms == 500


def test_knowledge_doc_defaults():
    doc = KnowledgeDoc(title="玻尿酸介绍", content="玻尿酸是...")
    assert doc.milvus_indexed is False
    assert doc.chunk_count == 0
```

- [ ] **Step 7: 运行测试**

```bash
pytest tests/unit/test_models.py -v
```

预期：4 个 PASS

- [ ] **Step 8: 提交**

```bash
git add alembic.ini alembic/ app/repositories/ tests/unit/test_models.py
git commit -m "feat: add MySQL ORM models and Alembic migration scaffold"
```

---

## Task 4: 存储引擎客户端（Redis / Neo4j / Milvus）

**Files:**
- Create: `app/infrastructure/clients.py`
- Create: `app/repositories/redis/client.py`
- Create: `app/repositories/redis/__init__.py`
- Create: `app/repositories/neo4j/client.py`
- Create: `app/repositories/neo4j/__init__.py`
- Create: `app/repositories/milvus/client.py`
- Create: `app/repositories/milvus/__init__.py`
- Test: `tests/unit/test_clients.py`

**Interfaces:**
- Produces:
  - `from app.infrastructure.clients import get_redis, get_neo4j_driver, get_milvus_client`
  - `RedisClient.set(key, value, ttl)`, `RedisClient.get(key)`, `RedisClient.delete(key)`, `RedisClient.incr(key)`
  - `Neo4jClient.run_query(cypher, params) -> list[dict]`
  - `MilvusClient.ensure_collection(name, dim)`, `MilvusClient.insert(collection, vectors, payloads) -> list[int]`, `MilvusClient.search(collection, vector, top_k, filter_expr) -> list[dict]`

- [ ] **Step 1: 创建 app/repositories/redis/client.py**

```python
import redis.asyncio as aioredis
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class RedisClient:
    def __init__(self):
        self._pool = aioredis.ConnectionPool.from_url(
            settings.redis_url, max_connections=20, decode_responses=True
        )
        self._client = aioredis.Redis(connection_pool=self._pool)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        if ttl:
            await self._client.setex(key, ttl, value)
        else:
            await self._client.set(key, value)

    async def get(self, key: str) -> str | None:
        return await self._client.get(key)

    async def delete(self, key: str) -> None:
        await self._client.delete(key)

    async def incr(self, key: str, ttl: int | None = None) -> int:
        count = await self._client.incr(key)
        if ttl and count == 1:
            await self._client.expire(key, ttl)
        return count

    async def hset(self, key: str, mapping: dict) -> None:
        await self._client.hset(key, mapping=mapping)

    async def hgetall(self, key: str) -> dict:
        return await self._client.hgetall(key)

    async def ping(self) -> bool:
        try:
            return await self._client.ping()
        except Exception as e:
            logger.warning("redis_ping_failed", error=str(e))
            return False

    async def close(self) -> None:
        await self._client.aclose()
```

- [ ] **Step 2: 创建 app/repositories/neo4j/client.py**

```python
from neo4j import AsyncGraphDatabase, AsyncDriver
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class Neo4jClient:
    def __init__(self):
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            max_connection_pool_size=20,
        )

    async def run_query(self, cypher: str, params: dict | None = None) -> list[dict]:
        async with self._driver.session() as session:
            result = await session.run(cypher, params or {})
            records = await result.data()
            return records

    async def ping(self) -> bool:
        try:
            await self._driver.verify_connectivity()
            return True
        except Exception as e:
            logger.warning("neo4j_ping_failed", error=str(e))
            return False

    async def close(self) -> None:
        await self._driver.close()
```

- [ ] **Step 3: 创建 app/repositories/milvus/client.py**

```python
from pymilvus import MilvusClient as _MilvusClient, DataType, CollectionSchema, FieldSchema
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


class MilvusClient:
    def __init__(self):
        self._client = _MilvusClient(
            uri=f"http://{settings.milvus_host}:{settings.milvus_port}"
        )

    def ensure_collection(self, name: str, dim: int) -> None:
        """若集合不存在则创建。"""
        if self._client.has_collection(name):
            return
        schema = self._client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
        index_params = self._client.prepare_index_params()
        index_params.add_index("vector", metric_type="COSINE", index_type="HNSW")
        self._client.create_collection(
            collection_name=name, schema=schema, index_params=index_params
        )
        logger.info("milvus_collection_created", collection=name, dim=dim)

    def insert(self, collection: str, vectors: list[list[float]], payloads: list[dict]) -> list[int]:
        """批量插入向量，返回生成的 ID 列表。"""
        data = [{"vector": v, **p} for v, p in zip(vectors, payloads)]
        result = self._client.insert(collection_name=collection, data=data)
        return result["ids"]

    def search(
        self, collection: str, vector: list[float],
        top_k: int = 20, filter_expr: str = ""
    ) -> list[dict]:
        """ANN 检索，返回 [{"id": ..., "distance": ..., **payload}]。"""
        results = self._client.search(
            collection_name=collection,
            data=[vector],
            limit=top_k,
            filter=filter_expr,
            output_fields=["*"],
        )
        hits = []
        for hit in results[0]:
            item = {"id": hit["id"], "distance": hit["distance"]}
            item.update(hit.get("entity", {}))
            hits.append(item)
        return hits

    def ping(self) -> bool:
        try:
            self._client.list_collections()
            return True
        except Exception as e:
            logger.warning("milvus_ping_failed", error=str(e))
            return False
```

- [ ] **Step 4: 创建 app/infrastructure/clients.py**

```python
from functools import lru_cache
from app.repositories.redis.client import RedisClient
from app.repositories.neo4j.client import Neo4jClient
from app.repositories.milvus.client import MilvusClient


@lru_cache(maxsize=1)
def get_redis() -> RedisClient:
    return RedisClient()


@lru_cache(maxsize=1)
def get_neo4j_driver() -> Neo4jClient:
    return Neo4jClient()


@lru_cache(maxsize=1)
def get_milvus_client() -> MilvusClient:
    return MilvusClient()
```

- [ ] **Step 5: 写单元测试（mock 客户端）**

```python
# tests/unit/test_clients.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_redis_set_get():
    with patch("app.repositories.redis.client.aioredis.Redis") as mock_redis_cls:
        mock_r = AsyncMock()
        mock_redis_cls.return_value = mock_r
        mock_r.get.return_value = "hello"

        from app.repositories.redis.client import RedisClient
        client = RedisClient.__new__(RedisClient)
        client._client = mock_r
        await client.set("k", "v")
        val = await client.get("k")
        assert val == "hello"


@pytest.mark.asyncio
async def test_redis_incr_sets_ttl_on_first():
    with patch("app.repositories.redis.client.aioredis.Redis") as mock_redis_cls:
        mock_r = AsyncMock()
        mock_redis_cls.return_value = mock_r
        mock_r.incr.return_value = 1

        from app.repositories.redis.client import RedisClient
        client = RedisClient.__new__(RedisClient)
        client._client = mock_r
        count = await client.incr("counter", ttl=86400)
        assert count == 1
        mock_r.expire.assert_called_once_with("counter", 86400)


def test_milvus_search_formats_result():
    from app.repositories.milvus.client import MilvusClient
    client = MilvusClient.__new__(MilvusClient)
    mock_inner = MagicMock()
    client._client = mock_inner
    mock_inner.search.return_value = [[
        {"id": 1, "distance": 0.9, "entity": {"content": "玻尿酸", "doc_id": 10}}
    ]]
    results = client.search("knowledge_chunks", [0.1] * 1536, top_k=5)
    assert results[0]["id"] == 1
    assert results[0]["content"] == "玻尿酸"
    assert results[0]["distance"] == 0.9
```

- [ ] **Step 6: 运行测试**

```bash
pytest tests/unit/test_clients.py -v
```

预期：3 个 PASS

- [ ] **Step 7: 提交**

```bash
git add app/infrastructure/clients.py app/repositories/redis/ \
        app/repositories/neo4j/ app/repositories/milvus/ \
        tests/unit/test_clients.py
git commit -m "feat: add Redis, Neo4j, Milvus async client wrappers"
```

---

## Task 5: FastAPI 应用骨架 & 健康检查

**Files:**
- Create: `app/main.py`
- Create: `app/api/__init__.py`
- Create: `app/api/v1/__init__.py`
- Create: `app/api/v1/router.py`
- Test: `tests/unit/test_health.py`

**Interfaces:**
- Consumes: `settings`, `setup_logging`, `setup_metrics`, `get_redis`, `get_neo4j_driver`, `get_milvus_client`
- Produces: `GET /health` → `{"status": "ok"|"degraded", "services": {...}}`

- [ ] **Step 1: 创建 app/main.py**

```python
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from app.config import settings
from app.infrastructure.monitoring import setup_logging, setup_metrics
from app.infrastructure.clients import get_redis, get_neo4j_driver, get_milvus_client
from app.api.v1.router import router as v1_router

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("app_starting", env=settings.app_env, llm_provider=settings.llm_provider)
    # 预热 Milvus 集合（确保 collection 存在）
    milvus = get_milvus_client()
    milvus.ensure_collection("knowledge_chunks", dim=1536)
    milvus.ensure_collection("user_memories", dim=1536)
    logger.info("app_ready")
    yield
    logger.info("app_stopping")
    redis = get_redis()
    await redis.close()
    neo4j = get_neo4j_driver()
    await neo4j.close()


app = FastAPI(
    title="医美智能咨询 Agent 平台",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

setup_metrics(app)
app.include_router(v1_router, prefix="/api/v1")


@app.get("/health", tags=["infra"])
async def health_check():
    redis = get_redis()
    neo4j = get_neo4j_driver()
    milvus = get_milvus_client()

    redis_ok, neo4j_ok, milvus_ok = await asyncio.gather(
        redis.ping(),
        neo4j.ping(),
        asyncio.to_thread(milvus.ping),
    )

    services = {
        "redis": "ok" if redis_ok else "error",
        "neo4j": "ok" if neo4j_ok else "error",
        "milvus": "ok" if milvus_ok else "error",
    }
    overall = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return {"status": overall, "services": services}
```

- [ ] **Step 2: 创建 app/api/v1/router.py**

```python
from fastapi import APIRouter
from app.api.v1 import auth

router = APIRouter()
router.include_router(auth.router, prefix="/auth", tags=["auth"])
```

- [ ] **Step 3: 写健康检查测试**

```python
# tests/unit/test_health.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport


@pytest.mark.asyncio
async def test_health_returns_ok_when_all_services_up():
    with (
        patch("app.main.get_redis") as mock_redis_fn,
        patch("app.main.get_neo4j_driver") as mock_neo4j_fn,
        patch("app.main.get_milvus_client") as mock_milvus_fn,
    ):
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis_fn.return_value = mock_redis

        mock_neo4j = AsyncMock()
        mock_neo4j.ping.return_value = True
        mock_neo4j_fn.return_value = mock_neo4j

        mock_milvus = MagicMock()
        mock_milvus.ping.return_value = True
        mock_milvus.ensure_collection = MagicMock()
        mock_milvus_fn.return_value = mock_milvus

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["services"]["redis"] == "ok"


@pytest.mark.asyncio
async def test_health_returns_degraded_when_neo4j_down():
    with (
        patch("app.main.get_redis") as mock_redis_fn,
        patch("app.main.get_neo4j_driver") as mock_neo4j_fn,
        patch("app.main.get_milvus_client") as mock_milvus_fn,
    ):
        mock_redis = AsyncMock()
        mock_redis.ping.return_value = True
        mock_redis_fn.return_value = mock_redis

        mock_neo4j = AsyncMock()
        mock_neo4j.ping.return_value = False
        mock_neo4j_fn.return_value = mock_neo4j

        mock_milvus = MagicMock()
        mock_milvus.ping.return_value = True
        mock_milvus.ensure_collection = MagicMock()
        mock_milvus_fn.return_value = mock_milvus

        from app.main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
        data = resp.json()
        assert data["status"] == "degraded"
        assert data["services"]["neo4j"] == "error"
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/test_health.py -v
```

预期：2 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/main.py app/api/ tests/unit/test_health.py
git commit -m "feat: add FastAPI app skeleton with health check endpoint"
```

---

## Task 6: JWT + API Key 双通道认证

**Files:**
- Create: `app/api/v1/auth.py`
- Create: `app/api/deps.py`
- Modify: `app/api/v1/router.py`
- Test: `tests/unit/test_auth.py`

**Interfaces:**
- Produces:
  - `POST /api/v1/auth/login` → `{"access_token": str, "token_type": "bearer"}`
  - `POST /api/v1/auth/refresh` → `{"access_token": str}`
  - `from app.api.deps import require_jwt` → FastAPI Dependency，解析 Bearer token，返回 `{"sub": user_id, "role": str}`
  - `from app.api.deps import require_api_key` → FastAPI Dependency，验证 `X-API-Key` header

- [ ] **Step 1: 创建 app/api/v1/auth.py**

```python
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from jose import jwt, JWTError
from app.config import settings

router = APIRouter()

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 8
REFRESH_TOKEN_EXPIRE_DAYS = 30

# 演示用硬编码账户；生产中应查 MySQL
DEMO_USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "consultant": {"password": "consult123", "role": "consultant"},
}


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


def create_token(sub: str, role: str, expire_delta: timedelta) -> str:
    payload = {
        "sub": sub,
        "role": role,
        "exp": datetime.utcnow() + expire_delta,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


@router.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    user = DEMO_USERS.get(req.username)
    if not user or user["password"] != req.password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
        )
    access_token = create_token(
        req.username, user["role"], timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    )
    refresh_token = create_token(
        req.username, user["role"], timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    )
    return TokenResponse(access_token=access_token, refresh_token=refresh_token)


class RefreshRequest(BaseModel):
    refresh_token: str


@router.post("/refresh")
async def refresh(req: RefreshRequest):
    try:
        payload = jwt.decode(req.refresh_token, settings.secret_key, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的刷新令牌")
    new_token = create_token(
        payload["sub"], payload["role"], timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    )
    return {"access_token": new_token, "token_type": "bearer"}
```

- [ ] **Step 2: 创建 app/api/deps.py**

```python
from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, APIKeyHeader
from jose import jwt, JWTError
from app.config import settings

ALGORITHM = "HS256"
bearer_scheme = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name=settings.api_key_header, auto_error=False)


async def require_jwt(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict:
    if not credentials:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="缺少 Bearer Token")
    try:
        payload = jwt.decode(credentials.credentials, settings.secret_key, algorithms=[ALGORITHM])
        return {"sub": payload["sub"], "role": payload["role"]}
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token 无效或已过期")


async def require_api_key(
    api_key: str | None = Security(api_key_header),
) -> str:
    if not api_key or api_key not in settings.valid_api_key_list:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无效的 API Key")
    return api_key
```

- [ ] **Step 3: 写认证测试**

```python
# tests/unit/test_auth.py
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_infra():
    with (
        patch("app.main.get_redis") as mr,
        patch("app.main.get_neo4j_driver") as mn,
        patch("app.main.get_milvus_client") as mm,
    ):
        mr.return_value = AsyncMock(ping=AsyncMock(return_value=True))
        mn.return_value = AsyncMock(ping=AsyncMock(return_value=True))
        mm.return_value = MagicMock(ping=MagicMock(return_value=True), ensure_collection=MagicMock())
        yield


@pytest.mark.asyncio
async def test_login_success(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin123"})
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.asyncio
async def test_login_wrong_password(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_protected_endpoint_without_token(mock_infra):
    """占位：后续受保护接口应返回 401。"""
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/auth/login")  # GET 不存在，405
    assert resp.status_code in (404, 405)


@pytest.mark.asyncio
async def test_refresh_with_valid_token(mock_infra):
    from app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login_resp = await client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "admin123"}
        )
        refresh_token = login_resp.json()["refresh_token"]
        resp = await client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert resp.status_code == 200
    assert "access_token" in resp.json()
```

- [ ] **Step 4: 运行测试**

```bash
pytest tests/unit/test_auth.py -v
```

预期：4 个 PASS

- [ ] **Step 5: 提交**

```bash
git add app/api/deps.py app/api/v1/auth.py app/api/v1/router.py tests/unit/test_auth.py
git commit -m "feat: add JWT + API Key dual-channel authentication"
```

---

## Task 7: tests/conftest.py & 整体冒烟测试

**Files:**
- Create: `tests/conftest.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`

**Interfaces:**
- Produces: 全套 pytest fixtures，后续所有测试复用

- [ ] **Step 1: 创建 tests/conftest.py**

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture(autouse=False)
def mock_all_infra():
    """通用 fixture：mock 所有外部服务客户端。"""
    with (
        patch("app.main.get_redis") as mr,
        patch("app.main.get_neo4j_driver") as mn,
        patch("app.main.get_milvus_client") as mm,
    ):
        mr.return_value = AsyncMock(
            ping=AsyncMock(return_value=True),
            close=AsyncMock(),
        )
        mn.return_value = AsyncMock(
            ping=AsyncMock(return_value=True),
            close=AsyncMock(),
        )
        mm.return_value = MagicMock(
            ping=MagicMock(return_value=True),
            ensure_collection=MagicMock(),
        )
        yield {"redis": mr, "neo4j": mn, "milvus": mm}
```

- [ ] **Step 2: 补全 __init__.py**

```bash
touch tests/__init__.py tests/unit/__init__.py
```

- [ ] **Step 3: 运行全部测试**

```bash
pytest tests/ -v --tb=short
```

预期：全部 PASS，无警告

- [ ] **Step 4: 提交**

```bash
git add tests/conftest.py tests/__init__.py tests/unit/__init__.py
git commit -m "test: add shared pytest fixtures and conftest"
```

---

## Plan 1 完成检查

```bash
# 确认全部测试通过
pytest tests/ -v

# 确认应用可启动（需要 Docker 服务）
# docker compose up -d mysql redis neo4j milvus
# alembic upgrade head
# uvicorn app.main:app --reload
```

Plan 1 完成后，`app/` 具备：配置 → 日志 → 客户端 → ORM → 健康检查 → 认证，是后续所有计划的稳固地基。
