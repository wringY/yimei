# 集成测试

本目录存放需要真实基础设施（MySQL/Redis/Milvus/Neo4j）的集成测试和端到端测试。

## 运行方式

集成测试需要 Docker Compose 服务运行中：

```bash
# 启动基础设施
docker compose up -d mysql redis neo4j milvus

# 等待服务就绪（约 30 秒）
docker compose exec app alembic upgrade head
docker compose exec app python data/mock/seed.py

# 运行集成测试
pytest tests/integration/ -v

# 或运行全量测试（含单元测试）
pytest tests/ -v
```

## 测试分类

- `test_agent_e2e.py` — Agent 端到端测试（真实 LLM + 真实检索）
- `test_graphrag_integration.py` — GraphRAG 三路检索集成测试
- `test_memory_integration.py` — 四类记忆读写集成测试

## 与单元测试的区别

| 维度 | 单元测试 (tests/unit/) | 集成测试 (tests/integration/) |
|------|----------------------|------------------------------|
| 依赖 | 全部 mock | 真实 Docker 服务 |
| 速度 | 毫秒级 | 秒级 |
| 目的 | 验证逻辑正确性 | 验证组件间协作 |
| CI | 每次提交 | 定期/发版前 |

## 注意事项

1. 集成测试会调用真实 LLM API，产生费用。设置 `RUN_INTEGRATION=1` 环境变量才会运行：
   ```bash
   RUN_INTEGRATION=1 pytest tests/integration/ -v
   ```
2. 默认情况下集成测试会被跳过（避免 CI 中意外产生 API 费用）
3. 测试数据使用 `data/mock/` 中的 Mock 数据，测试后自动清理
