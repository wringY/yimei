import pytest
from app.services.lead_score.trainer import FeatureExtractor, ModelTrainer, _budget_tier


def test_budget_tier_zero_for_no_budget():
    assert _budget_tier(None, None) == 0


def test_budget_tier_classification():
    assert _budget_tier(1000, 3000) == 1    # avg=2000 < 5000
    assert _budget_tier(10000, 20000) == 2  # avg=15000
    assert _budget_tier(50000, 100000) == 4  # avg=75000


def test_feature_extractor_returns_all_features():
    extractor = FeatureExtractor()
    features = extractor.extract(
        procedural_data={
            "session_count": 5,
            "price_inquiry_count": 3,
            "active_days": 30,
            "intent_keyword_count": 2,
        },
        customer_data={"budget_min": 5000, "budget_max": 20000},
    )
    from app.services.lead_score.model import FEATURE_NAMES
    for name in FEATURE_NAMES:
        assert name in features, f"Missing feature: {name}"
    assert features["budget_tier"] == 2


def test_model_trainer_raises_on_insufficient_data():
    trainer = ModelTrainer()
    with pytest.raises(ValueError, match="训练数据不足"):
        trainer.train(
            features_list=[{"session_count": 1}] * 5,
            labels=[0, 1, 0, 1, 0],
        )


def test_model_trainer_saves_pkl_files(tmp_path, monkeypatch):
    import app.services.lead_score.trainer as trainer_module
    monkeypatch.setattr(trainer_module, "MODEL_DIR", tmp_path)

    import numpy as np
    np.random.seed(42)
    features = [
        {
            "session_count": i,
            "price_inquiry_count": i % 5,
            "budget_tier": i % 5,
            "active_days": i * 2,
            "intent_keyword_count": i % 3,
        }
        for i in range(20)
    ]
    labels = [1 if i > 10 else 0 for i in range(20)]

    trainer = ModelTrainer()
    xgb_path, kmeans_path = trainer.train(features, labels, version=9999)
    assert (tmp_path / "xgboost_v9999.pkl").exists()
    assert (tmp_path / "kmeans_v9999.pkl").exists()
