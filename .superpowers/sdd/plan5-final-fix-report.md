# Plan 5 Final Fix Report

**Date:** 2026-07-06  
**Scope:** 5 issues from Plan 5 final review (C-1, I-1, I-2, I-3, I-6)

---

## Issues Fixed

### C-1 — SQLAlchemy JSON 原地 mutation 静默丢失
**File:** `app/services/profile/inferred_profile.py`

`update()` 方法中将：
```python
current = c.inferred_profile or dict(DEFAULT_INFERRED_PROFILE)
```
改为：
```python
current = dict(c.inferred_profile) if c.inferred_profile else copy.deepcopy(DEFAULT_INFERRED_PROFILE)
```
确保 `current` 始终是新对象，SQLAlchemy 能正确检测到 `c.inferred_profile` 的变更（同时结合 I-1 一并使用 deepcopy）。

---

### I-1 — DEFAULT_INFERRED_PROFILE 浅拷贝导致 interest_categories 列表共享
**File:** `app/services/profile/inferred_profile.py`

- 在文件顶部加 `import copy`
- 将所有 `dict(DEFAULT_INFERRED_PROFILE)` 替换为 `copy.deepcopy(DEFAULT_INFERRED_PROFILE)`（`get()` 方法的两处返回路径，`update()` 方法的 fallback 路径）

---

### I-2 — surgery_records 字段缺失
**Files:** `app/services/profile/base_profile.py`, `app/api/v1/customers.py`

1. `_to_dict()` 中添加 `"surgery_records": c.surgery_records`
2. `BaseProfileService.create()` 中添加 `surgery_records=data.get("surgery_records")`
3. `CustomerCreate` Pydantic 模型中添加 `surgery_records: dict | None = None`

---

### I-3 — update() 方法缺少 is_active 软删除过滤
**Files:** `app/services/profile/base_profile.py`, `app/services/profile/inferred_profile.py`

两处 `update()` 查询均加入 `Customer.is_active == True` 过滤，防止对已软删除客户进行写操作。

---

### I-6 — Reflection Redis key 统一使用 customer_id（注释说明）
**File:** `app/services/profile/inferred_profile.py`

- 在 `REFLECTION_KEY_PREFIX` 常量处添加注释说明 key 使用 customer_id（整型 DB 主键）
- 在 `save_reflection` 和 `get_reflection` 方法 docstring 中明确说明 key 格式与 `AgentState.user_id`（字符串用户名）的区别，避免混用

---

## Test Results

**Environment:** python3.11, 102 collectable tests（另有 2 个测试文件因 transformers/sentence_transformers 版本不兼容无法 collect，属预存在环境问题）

| 状态 | 数量 |
|------|------|
| Passed | 86 |
| Failed（预存在，非本次引入） | 8 |
| Errors（预存在，非本次引入） | 8 |

本次修改前后测试结果完全一致（已通过 git stash 对比验证），无新增失败。

预存在失败原因：
- `test_health.py` (3)：需要真实数据库连接
- `test_reranker.py` (3)：transformers 版本不兼容
- `test_auth.py` / `test_customers_api.py` / `test_knowledge_api.py` (8 errors)：fastapi TestClient 与当前依赖版本冲突

---

## Files Modified

- `app/services/profile/inferred_profile.py` — C-1, I-1, I-3, I-6
- `app/services/profile/base_profile.py` — I-2, I-3
- `app/api/v1/customers.py` — I-2
