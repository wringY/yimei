"""运行此脚本生成 Mock 预训练模型，用于快速启动验证。"""
import pickle
import numpy as np
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

np.random.seed(42)
N = 200

# 特征：对话次数、询价频率、预算分段(0-4)、活跃天数、意向词频
X = np.column_stack([
    np.random.randint(1, 30, N),       # session_count
    np.random.randint(0, 10, N),       # price_inquiry_count
    np.random.randint(0, 5, N),        # budget_tier
    np.random.randint(1, 90, N),       # active_days
    np.random.randint(0, 5, N),        # intent_keyword_count
])
# 标签：高分(1) vs 低分(0)
y = (X[:, 0] + X[:, 1] * 2 + X[:, 2] > 12).astype(int)

# 训练 XGBoost
xgb = XGBClassifier(n_estimators=50, max_depth=4, eval_metric="logloss", random_state=42)
xgb.fit(X, y)
with open(OUTPUT_DIR / "xgboost_v1.pkl", "wb") as f:
    pickle.dump(xgb, f)
print("✅ xgboost_v1.pkl saved")

# 训练 K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans.fit(X)
with open(OUTPUT_DIR / "kmeans_v1.pkl", "wb") as f:
    pickle.dump(kmeans, f)
print("✅ kmeans_v1.pkl saved")
