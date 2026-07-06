import pickle
import numpy as np
from pathlib import Path
from functools import lru_cache
from app.infrastructure.monitoring import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [
    "session_count",
    "price_inquiry_count",
    "budget_tier",      # 0-4 分段
    "active_days",
    "intent_keyword_count",
]

# K-Means cluster index → CustomerCluster 枚举值（按业务含义手动映射）
CLUSTER_MAP = {
    0: "high_intent_high_value",
    1: "high_intent_low_budget",
    2: "low_intent_high_potential",
    3: "silent_churn_risk",
}

DEFAULT_MODEL_DIR = Path("data/mock/models")


class LeadScoreModel:
    def __init__(self):
        self._xgb = None
        self._kmeans = None
        self._loaded = False

    def load(self, xgb_path: str | None = None, kmeans_path: str | None = None) -> None:
        xgb_path = xgb_path or str(DEFAULT_MODEL_DIR / "xgboost_v1.pkl")
        kmeans_path = kmeans_path or str(DEFAULT_MODEL_DIR / "kmeans_v1.pkl")
        try:
            with open(xgb_path, "rb") as f:
                self._xgb = pickle.load(f)
            with open(kmeans_path, "rb") as f:
                self._kmeans = pickle.load(f)
            self._loaded = True
            logger.info("lead_score_model_loaded", xgb=xgb_path)
        except Exception as e:
            logger.error("lead_score_model_load_failed", error=str(e))

    def _extract_features(self, features: dict) -> np.ndarray:
        row = [float(features.get(name, 0)) for name in FEATURE_NAMES]
        return np.array([row])

    def predict(self, features: dict) -> tuple[int, str]:
        """
        返回 (lead_score_0_100, cluster_name)。
        若模型未加载，返回 (0, 'silent_churn_risk')。
        """
        if not self._loaded:
            logger.warning("lead_score_model_not_loaded")
            return 0, "silent_churn_risk"
        try:
            X = self._extract_features(features)
            prob = float(self._xgb.predict_proba(X)[0][1])
            score = max(0, min(100, int(round(prob * 100))))
            cluster_idx = int(self._kmeans.predict(X)[0])
            cluster_name = CLUSTER_MAP.get(cluster_idx, "silent_churn_risk")
            return score, cluster_name
        except Exception as e:
            logger.error("lead_score_predict_failed", error=str(e))
            return 0, "silent_churn_risk"


@lru_cache(maxsize=1)
def get_lead_score_model() -> LeadScoreModel:
    model = LeadScoreModel()
    model.load()
    return model
