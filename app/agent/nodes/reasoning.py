import json
from datetime import date
from app.agent.state import AgentState
from app.infrastructure.llm import get_llm, get_small_llm
from app.infrastructure.clients import get_redis
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

# 与 InferredProfileService 保持一致的 Redis key 前缀和 TTL
REFLECTION_KEY_PREFIX = "reflection"
REFLECTION_TTL = 604800  # 7 天

# L2 触发关键词
L2_KEYWORDS = ["多少钱", "价格", "比较", "纠结", "不知道", "犹豫", "哪个好", "贵不贵"]


def _is_key_action(text: str) -> bool:
    return any(kw in text for kw in L2_KEYWORDS)


async def _save_reflection(customer_id: int, reflection: dict) -> None:
    """将 Memory Reflection 写入 Redis（TTL 7天），供 CRM 策略读取。"""
    if not customer_id:
        return
    try:
        redis = get_redis()
        key = f"{REFLECTION_KEY_PREFIX}:{customer_id}"
        await redis.set(key, json.dumps(reflection, ensure_ascii=False), ttl=REFLECTION_TTL)
    except Exception as e:
        logger.warning("reflection_save_failed", customer_id=customer_id, error=str(e))


async def _l3_gate_pass(state: AgentState) -> bool:
    if state.get("lead_score", 0) < settings.l3_lead_score_min:
        return False
    if len(state.get("messages", [])) < settings.l3_min_turns * 2:
        return False
    redis = get_redis()
    today = date.today().isoformat()
    count = await redis.incr(f"l3_count:{today}", ttl=86400)
    if count == -1:  # Redis 故障：fail-closed，不触发 L3
        logger.warning("l3_gate_redis_failed", action="deny_l3")
        return False
    if count > settings.l3_daily_limit:
        logger.warning("l3_daily_limit_reached", count=count)
        return False
    return True


async def reasoning_node(state: AgentState) -> dict:
    """三级推理门控。"""
    try:
        last_msg = state["messages"][-1].content if state["messages"] else ""

        # L1：规则引擎，零 LLM 成本
        if not _is_key_action(last_msg):
            return {
                "reflection_level": 1,
                "reflection_output": {"level": "L1", "insights": []},
            }

        # L2：小模型轻量检测
        if not await _l3_gate_pass(state):
            small_llm = get_small_llm()
            prompt = (
                f"用户说：{last_msg}\n"
                f"请简短分析：当前决策障碍是什么？输出JSON：{{\"barriers\": [...], \"interest_shift\": \"...\"}}"
            )
            from app.infrastructure.llm_tracker import tracked_ainvoke
            response = await tracked_ainvoke(
                small_llm, prompt,
                node_name="reasoning_l2",
                session_id=state.get("session_id"),
                customer_id=state.get("customer_id"),
                level="l2",
            )
            reflection = {
                "level": "L2",
                "raw": response.content,
                "barriers_detected": True,
            }
            customer_id = state.get("customer_id") or 0
            await _save_reflection(customer_id, reflection)
            return {
                "reflection_level": 2,
                "reflection_output": reflection,
            }

        # L3：大模型深度推理
        llm = get_llm()
        memory_str = state["memory_context"].to_prompt_str() if state.get("memory_context") else ""
        prompt = (
            f"客户背景：{memory_str}\n"
            f"最新消息：{last_msg}\n"
            f"请深度分析：转化阻力、兴趣迁移趋势、当前决策障碍。"
            f"输出JSON：{{\"barriers\": [...], \"interest_shift\": \"...\", \"conversion_obstacles\": [...]}}"
        )
        from app.infrastructure.llm_tracker import tracked_ainvoke
        response = await tracked_ainvoke(
            llm, prompt,
            node_name="reasoning_l3",
            session_id=state.get("session_id"),
            customer_id=state.get("customer_id"),
            level="l3",
        )
        reflection = {
            "level": "L3",
            "raw": response.content,
            "deep_analysis": True,
        }
        customer_id = state.get("customer_id") or 0
        await _save_reflection(customer_id, reflection)

        # L3 触发推断画像更新（设计文档要求：L3 推理产出更新 Inferred Profile）
        await _update_inferred_profile(customer_id, response.content, state)

        return {
            "reflection_level": 3,
            "reflection_output": reflection,
        }
    except Exception as e:
        logger.warning("reasoning_node_failed", error=str(e))
        return {
            "reflection_level": 1,
            "reflection_output": {"level": "L1_fallback"},
            "node_errors": state.get("node_errors", []) + [str(e)],
        }


async def _update_inferred_profile(customer_id: int, llm_output: str, state: AgentState) -> None:
    """L3 推理后从输出中提取画像字段，更新 Inferred Profile。

    LLM 输出含 interest_shift 等字段，简单解析后更新推断画像。
    失败降级，不影响主流程。
    """
    if not customer_id:
        return
    try:
        import json
        from app.repositories.mysql.base import AsyncSessionLocal
        from app.services.profile.inferred_profile import InferredProfileService
        from app.infrastructure.clients import get_redis

        # 尝试从 LLM 输出解析 JSON
        updates = {}
        try:
            # LLM 可能输出非纯 JSON，尝试提取
            start = llm_output.find("{")
            end = llm_output.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(llm_output[start:end])
                if parsed.get("interest_shift"):
                    interests = parsed["interest_shift"]
                    if isinstance(interests, str):
                        updates["interest_categories"] = [interests]
                # barriers 数量反映风险敏感度
                barriers = parsed.get("barriers") or []
                if isinstance(barriers, list) and len(barriers) > 2:
                    updates["risk_sensitivity"] = 0.7
                # 转化障碍多 → 价格敏感度可能高
                obstacles = parsed.get("conversion_obstacles") or []
                if isinstance(obstacles, list) and any(
                    "价格" in str(o) or "预算" in str(o) for o in obstacles
                ):
                    updates["price_sensitivity"] = 0.8
        except (json.JSONDecodeError, ValueError):
            pass

        if not updates:
            return

        async with AsyncSessionLocal() as db:
            redis = get_redis()
            inferred_svc = InferredProfileService(db, redis)
            await inferred_svc.update(
                customer_id=customer_id,
                updates=updates,
                trigger="l3_reasoning",
            )
            await db.commit()
        logger.info(
            "inferred_profile_updated_by_l3",
            customer_id=customer_id,
            fields=list(updates.keys()),
        )
    except Exception as e:
        logger.warning("inferred_profile_l3_update_failed", customer_id=customer_id, error=str(e))
