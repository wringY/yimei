import structlog
import logging
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram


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


# ---------------------------------------------------------------------------
# 自定义 Prometheus 指标（业务级，补充 Instrumentator 的 HTTP 级指标）
# ---------------------------------------------------------------------------

# LLM 调用次数与 token 用量（按 model + node_name + level 维度）
LLM_CALLS_TOTAL = Counter(
    "yimei_llm_calls_total",
    "Total LLM invocations",
    ["model", "node_name", "level"],
)
LLM_INPUT_TOKENS_TOTAL = Counter(
    "yimei_llm_input_tokens_total",
    "Total input tokens consumed by LLM calls",
    ["model", "node_name"],
)
LLM_OUTPUT_TOKENS_TOTAL = Counter(
    "yimei_llm_output_tokens_total",
    "Total output tokens produced by LLM calls",
    ["model", "node_name"],
)

# LLM 调用延迟分布（毫秒）
LLM_LATENCY_MS = Histogram(
    "yimei_llm_latency_ms",
    "LLM invocation latency in milliseconds",
    ["model", "node_name"],
    buckets=[100, 300, 500, 1000, 2000, 5000, 10000, 30000],
)

# GraphRAG 检索结果数
RAG_RESULTS = Histogram(
    "yimei_rag_results",
    "Number of documents returned by HybridRetriever",
    ["intent"],
    buckets=[0, 1, 3, 5, 10, 20],
)


def setup_metrics(app) -> None:
    """将 Prometheus instrumentator 挂载到 FastAPI app。"""
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
