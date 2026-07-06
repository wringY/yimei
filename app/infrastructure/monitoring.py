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
