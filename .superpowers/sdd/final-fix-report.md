# Final Fix Report — Critical Issues

Date: 2026-07-06

## Summary

All 4 critical issues have been resolved. 17 tests pass (16 original + 1 new).

---

## C1: `/health` 缺少 MySQL 检查

**文件：** `app/main.py`

新增 `_ping_mysql()` 异步函数（使用懒加载 import 避免破坏测试环境）。在 `health_check()` 的 `asyncio.gather()` 中加入 `_ping_mysql()`，并在 `services` 字典中新增 `"mysql"` 键。

懒加载设计原因：`app.repositories.mysql.base` 在模块级别创建 SQLAlchemy 引擎，要求 `aiomysql` 已安装。测试环境未安装该驱动，因此将 import 移入函数内部，使其仅在实际调用时触发，便于测试 mock。

---

## C2: Refresh Token 可当 Access Token 使用

**文件：** `app/api/v1/auth.py`、`app/api/deps.py`

- `create_token()` 新增 `token_type: str = "access"` 参数，写入 payload 的 `"type"` 字段。
- 登录端点：access token 传 `token_type="access"`，refresh token 传 `token_type="refresh"`。
- `/refresh` 端点：验证 `payload.get("type") == "refresh"`，否则返回 401。
- `require_jwt`（deps.py）：验证 `payload.get("type") == "access"`，否则返回 401。

---

## C3: Demo 密码无时间安全比较

**文件：** `app/api/v1/auth.py`

- 引入 `secrets` 标准库。
- 将 `user["password"] != req.password` 替换为 `not secrets.compare_digest(user["password"], req.password)`，防止 timing attack。
- 新增生产环境 guard：当 `settings.app_env == "production"` 时，登录端点直接返回 501 Not Implemented，提示"生产环境请使用数据库用户"。

---

## C4: Milvus standalone 配置错误

**文件：** `docker-compose.yml`

删除 milvus 服务中的 `environment:` 块及其两个空字符串值：
- `ETCD_ENDPOINTS: ""`
- `MINIO_ADDRESS: ""`

这两行会覆盖容器内嵌的默认值，导致 Milvus standalone 启动失败。

---

## 测试结果

```
17 passed in 1.13s
```

新增测试：`test_health_returns_degraded_when_mysql_down`（验证 MySQL 不可达时返回 degraded 状态）。

## 修改文件清单

| 文件 | 变更 |
|------|------|
| `app/main.py` | 新增 `_ping_mysql()`，更新 `health_check()` |
| `app/api/v1/auth.py` | 新增 `token_type` 参数，`secrets.compare_digest`，生产环境 guard |
| `app/api/deps.py` | `require_jwt` 验证 token type |
| `docker-compose.yml` | 删除 Milvus 空字符串环境变量 |
| `tests/unit/test_health.py` | 更新现有测试 mock，新增 MySQL down 测试 |
| `tests/unit/test_auth.py` | 更新 `mock_infra` fixture，加入 `_ping_mysql` mock |
| `tests/conftest.py` | 更新 `mock_all_infra` fixture，加入 `_ping_mysql` mock |
