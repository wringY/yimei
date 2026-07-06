import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture(autouse=False)
def mock_all_infra():
    """通用 fixture：mock 所有外部服务客户端。"""
    with (
        patch("app.main.get_redis") as mr,
        patch("app.main.get_neo4j_driver") as mn,
        patch("app.main.get_milvus_client") as mm,
        patch("app.main._ping_mysql", new=AsyncMock(return_value=True)) as mmy,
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
        yield {"redis": mr, "neo4j": mn, "milvus": mm, "mysql": mmy}
