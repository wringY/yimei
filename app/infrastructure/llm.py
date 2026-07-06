from functools import lru_cache
from langchain_openai import ChatOpenAI
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)


def _make_llm(model: str, temperature: float = 0.7) -> ChatOpenAI:
    """创建 ChatOpenAI 实例，支持 OpenAI 和 DeepSeek 提供商。"""
    if settings.llm_provider == "openai":
        return ChatOpenAI(
            model=model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )
    else:
        return ChatOpenAI(
            model=model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=temperature,
        )


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """主模型（L3 深度推理 + 回答生成）。"""
    logger.info("llm_initialized", provider=settings.llm_provider, model=settings.llm_model)
    return _make_llm(settings.llm_model)


@lru_cache(maxsize=1)
def get_small_llm() -> ChatOpenAI:
    """小模型（L2 轻量检测）。"""
    logger.info("small_llm_initialized", provider=settings.llm_provider, model=settings.llm_small_model)
    return _make_llm(settings.llm_small_model, temperature=0.3)
