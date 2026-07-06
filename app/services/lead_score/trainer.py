import pickle
import numpy as np
from datetime import datetime
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from app.services.lead_score.model import FEATURE_NAMES, CLUSTER_MAP
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

MODEL_DIR = Path("data/models")


def _budget_tier(budget_min: float | None, budget_max: float | None) -> int:
    """将预算范围转为 0-4 分段。"""
    avg = ((budget_min or 0) + (budget_max or 0)) / 2
    if avg == 0:
        return 0
    elif avg < 5000:
        return 1
    elif avg <= 15000:
        return 2
    elif avg < 30000:
        return 3
    else:
        return 4


class FeatureExtractor:
    def extract(self, procedural_data: dict, customer_data: dict) -> dict:
        """从行为数据 + 客户数据中提取模型特征。"""
        return {
            "session_count": procedural_data.get("session_count", 0),
            "price_inquiry_count": procedural_data.get("price_inquiry_count", 0),
            "budget_tier": _budget_tier(
                customer_data.get("budget_min"),
                customer_data.get("budget_max"),
            ),
            "active_days": procedural_data.get("active_days", 0),
            "intent_keyword_count": procedural_data.get("intent_keyword_count", 0),
        }


async def save_model_version_async(version: int, xgb_path: str, kmeans_path: str) -> None:
    """异步写入模型版本记录到 MySQL。供 train() 内部及外部调用方使用。"""
    from app.repositories.mysql.base import AsyncSessionLocal
    from app.repositories.mysql.models import ModelVersion

    async with AsyncSessionLocal() as db:
        record = ModelVersion(
            model_type="xgboost+kmeans",
            version=version,
            file_path=xgb_path,
            is_active=True,
        )
        db.add(record)
        await db.commit()
        logger.info("model_version_saved", version=version)


class ModelTrainer:
    def train(
        self,
        features_list: list[dict],
        labels: list[int],
        version: int | None = None,
    ) -> tuple[str, str]:
        """训练 XGBoost + K-Means，保存到 data/models/，返回文件路径。"""
        if not features_list or len(features_list) < 10:
            raise ValueError(
                f"训练数据不足：需要至少 10 条，实际 {len(features_list)} 条"
            )

        version = version or int(datetime.utcnow().timestamp())
        X = np.array([[f.get(name, 0) for name in FEATURE_NAMES] for f in features_list])
        y = np.array(labels)

        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            eval_metric="logloss",
            random_state=42,
        )
        xgb.fit(X, y)

        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans.fit(X)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        xgb_path = str(MODEL_DIR / f"xgboost_v{version}.pkl")
        kmeans_path = str(MODEL_DIR / f"kmeans_v{version}.pkl")

        with open(xgb_path, "wb") as f:
            pickle.dump(xgb, f)
        with open(kmeans_path, "wb") as f:
            pickle.dump(kmeans, f)

        logger.info("model_trained", version=version, samples=len(features_list))
        import asyncio
        try:
            asyncio.run(save_model_version_async(version, xgb_path, kmeans_path))
        except Exception as e:
            logger.warning("model_version_save_failed", error=str(e))
        return xgb_path, kmeans_path
