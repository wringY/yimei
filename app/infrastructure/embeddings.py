from functools import lru_cache
from openai import OpenAI
from app.config import settings
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

EMBED_MODEL = "text-embedding-3-small"  # 1536 维
EMBED_DIM = 1536


class Embedder:
    def __init__(self):
        if settings.llm_provider == "openai":
            self._client = OpenAI(api_key=settings.openai_api_key)
        else:
            # DeepSeek 兼容 OpenAI embedding 接口
            self._client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量 embedding，最多 100 条/次。"""
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=settings.embed_model,
            input=texts,
        )
        vectors = [item.embedding for item in response.data]
        logger.debug("embedded_texts", count=len(texts), dim=len(vectors[0]))
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
