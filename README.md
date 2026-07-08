# 医美机构智能咨询与客户生命周期管理 Agent 平台

基于 LangGraph + GPT-4o/DeepSeek-V3 的企业级医美智能咨询平台。

## 技术架构

- **Agent 框架**: LangGraph（Single Agent + Tool Calling）
- **知识检索**: Hybrid GraphRAG（BM25 + Milvus + Neo4j + Reranker）
- **记忆系统**: 四类认知记忆（情节/语义/程序/事实）
- **用户画像**: 360° 三层画像 + 双轨认知诊断
- **Lead Score**: XGBoost + K-Means 分群
- **后端**: FastAPI + Celery + Docker Compose

## 快速启动

### 1. 环境准备

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY 或 OPENAI_API_KEY
```

### 2. 生成 Mock 模型（首次运行）

```bash
python data/mock/models/generate_mock_models.py
```

### 3. 启动全部服务

```bash
docker compose up -d
```

### 4. 初始化数据库 & 导入 Mock 数据

```bash
# 等待 MySQL 就绪（约 30 秒）
docker compose exec app alembic upgrade head
docker compose exec app python data/mock/seed.py
```

### 5. 访问

- **管理后台**: http://localhost（用户名：admin，密码：admin123）
- **API 文档**: http://localhost/api/docs
- **健康检查**: http://localhost/health
- **Prometheus 指标**: http://localhost:9090
- **Grafana 看板**: http://localhost:3000（用户名：admin，密码：admin，看板已自动加载）

## API 认证

### 获取 JWT Token

```bash
curl -X POST http://localhost/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}'
```

响应示例：

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

### 使用 JWT 调用 API

```bash
curl http://localhost/api/v1/chat/stream?message=玻尿酸多少钱 \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."
```

## 生产数据导入

### 导入知识库

```bash
python data/scripts/import_knowledge.py --file /path/to/knowledge.json
```

知识库格式：

```json
[
  {
    "title": "玻尿酸注射指南",
    "category": "procedure",
    "content": "玻尿酸是一种...",
    "tags": ["肌肤护理", "注射"]
  }
]
```

### 导入客户数据

```bash
python data/scripts/import_customers.py --file /path/to/customers.csv
```

CSV 格式：

```csv
name,phone,age,service_interest
张三,13800138000,28,玻尿酸
李四,13800138001,32,隆鼻
```

## 运行测试

```bash
# 运行全部测试
pytest tests/ -v --cov=app --cov-report=term-missing

# 运行特定模块测试
pytest tests/test_agent/ -v

# 运行单个测试文件
pytest tests/test_api/test_auth.py -v
```

## 项目结构

```
yimei/
├── app/                    # FastAPI 应用核心
│   ├── api/               # HTTP 路由层
│   │   ├── v1/
│   │   │   ├── auth.py   # 认证端点
│   │   │   ├── chat.py   # 聊天端点
│   │   │   ├── customer.py # 客户管理端点
│   │   │   └── crm.py    # CRM 端点
│   │   └── admin/         # 管理后台 API (dashboard/customers/memory)
│   ├── agent/             # LangGraph Agent
│   │   ├── nodes.py       # Agent 节点定义
│   │   ├── tools.py       # 工具集（知识检索/CRM/画像）
│   │   └── graph.py       # 计算图定义
│   ├── services/          # 业务逻辑层
│   │   ├── agent_service.py        # Agent 编排
│   │   ├── graphrag_service.py     # 混合图RAG
│   │   ├── memory_service.py       # 认知记忆
│   │   ├── profile_service.py      # 用户画像
│   │   ├── lead_score_service.py   # Lead 评分
│   │   └── crm_service.py          # CRM 业务逻辑
│   ├── repositories/      # 数据访问层
│   │   ├── mysql.py       # MySQL 操作
│   │   ├── redis.py       # Redis 缓存
│   │   ├── neo4j.py       # Neo4j 图数据库
│   │   └── milvus.py      # Milvus 向量库
│   ├── infrastructure/    # 基础设施
│   │   ├── llm.py         # LLM 客户端
│   │   ├── embedding.py   # Embedding 服务
│   │   ├── monitoring.py  # 可观测性
│   │   └── clients.py     # 三方服务客户端
│   ├── config.py          # 配置管理
│   └── main.py            # FastAPI 应用入口
├── worker/                # Celery 异步任务
│   ├── tasks.py          # 任务定义
│   └── config.py         # Celery 配置
├── admin_ui/             # 管理后台（无构建）
│   ├── index.html        # 仪表盘
│   ├── customers.html    # 客户管理
│   ├── memory.html       # 记忆管理
│   ├── crm.html          # CRM 看板
│   └── static/           # CSS/JS 资源
├── data/                 # 数据相关
│   ├── mock/             # Mock 医美数据
│   │   ├── models/       # 模型文件
│   │   ├── seed.py       # 数据导入脚本
│   │   ├── customers.json # Mock 客户数据
│   │   ├── knowledge_docs.json # Mock 知识库
│   │   └── neo4j_graph.cypher  # Neo4j 图数据
│   └── scripts/          # 生产数据导入脚本
├── alembic/              # 数据库迁移
├── tests/                # 单元测试
├── docker-compose.yml    # 容器编排
├── .env.example          # 环境变量模板
├── Dockerfile            # 应用容器镜像
└── README.md            # 本文档
```

## 环境变量

复制 `.env.example` 到 `.env` 并填入以下关键变量：

```bash
# LLM 配置（二选一）
DEEPSEEK_API_KEY=sk-xxx
# OPENAI_API_KEY=sk-xxx

# 数据库
MYSQL_URL=mysql+pymysql://user:password@db:3306/yimei
REDIS_URL=redis://redis:6379/0
NEO4J_URL=neo4j://neo4j:7687
NEO4J_AUTH=neo4j:password

# Milvus 向量库
MILVUS_HOST=milvus
MILVUS_PORT=19530

# 应用配置
LOG_LEVEL=INFO
DEBUG=False
```

## Docker Compose 服务

```yaml
services:
  app:           # FastAPI 应用
  mysql:         # MySQL 数据库
  redis:         # Redis 缓存
  neo4j:         # Neo4j 图数据库
  milvus:        # Milvus 向量库
  worker:        # Celery 异步任务
  nginx:         # 反向代理（可选）
```

## API 文档

启动后访问 **http://localhost/api/docs** 获取完整 OpenAPI 文档，包含：

- 认证（JWT）
- 聊天（流式/非流式）
- 客户管理（CRUD）
- CRM（看板/分析）
- Admin（用户管理/系统配置）

## 常见问题

### MySQL 连接超时

容器启动后需要 30 秒 MySQL 就绪，重试：

```bash
docker compose exec app alembic upgrade head
```

### 向量库初始化失败

确保 Milvus 完全启动：

```bash
docker compose logs milvus
```

### LLM API 返回 401

检查 `.env` 中的 API Key 是否正确，或使用有效的 API Key 重新生成。

## 开发指南

### 添加新的 Agent 工具

1. 在 `app/agent/tools.py` 中定义工具函数
2. 添加 Tool Schema 标注
3. 在 `app/agent/nodes.py` 中注册工具

### 添加新的数据源

1. 在 `app/repositories/` 中实现数据访问类
2. 在 `app/services/` 中添加业务逻辑
3. 在 `app/api/` 中暴露 API 端点

### 运行单个测试

```bash
pytest tests/test_agent/test_nodes.py::test_process_query -v
```

## 生产部署

### 使用 Docker Compose 部署

```bash
# 构建镜像
docker compose build

# 启动所有服务
docker compose up -d

# 查看日志
docker compose logs -f app

# 停止服务
docker compose down
```

### 使用 Kubernetes 部署

参考 `k8s/` 目录的配置文件（如果存在）。

## 监控和日志

- **FastAPI 日志**: `docker compose logs app`
- **数据库日志**: `docker compose logs mysql`
- **Worker 日志**: `docker compose logs worker`
- **应用健康检查**: http://localhost/health

## 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

## 许可证

本项目采用 MIT 许可证。

## 联系方式

- 问题反馈: [GitHub Issues](https://github.com/your-repo/issues)
- 邮件: support@example.com
