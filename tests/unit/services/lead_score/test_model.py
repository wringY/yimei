import pytest
import pickle
import numpy as np
from unittest.mock import MagicMock, patch
from app.services.lead_score.model import LeadScoreModel, CLUSTER_MAP, FEATURE_NAMES


def test_feature_names_match_expected():
    assert "session_count" in FEATURE_NAMES
    assert "price_inquiry_count" in FEATURE_NAMES
    assert len(FEATURE_NAMES) == 5


def test_cluster_map_covers_all_four_groups():
    assert len(CLUSTER_MAP) == 4
    values = set(CLUSTER_MAP.values())
    assert "high_intent_high_value" in values
    assert "silent_churn_risk" in values


def test_predict_returns_defaults_when_not_loaded():
    model = LeadScoreModel()
    score, cluster = model.predict({"session_count": 10})
    assert score == 0
    assert cluster == "silent_churn_risk"


def test_predict_returns_valid_score_and_cluster():
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.return_value = np.array([[0.3, 0.7]])
    mock_kmeans = MagicMock()
    mock_kmeans.predict.return_value = np.array([0])

    model = LeadScoreModel()
    model._xgb = mock_xgb
    model._kmeans = mock_kmeans
    model._loaded = True

    score, cluster = model.predict({"session_count": 10, "price_inquiry_count": 3})
    assert score == 70
    assert cluster == "high_intent_high_value"


def test_predict_score_clamped_to_0_100():
    mock_xgb = MagicMock()
    mock_xgb.predict_proba.return_value = np.array([[0.0, 1.0]])
    mock_kmeans = MagicMock()
    mock_kmeans.predict.return_value = np.array([1])

    model = LeadScoreModel()
    model._xgb = mock_xgb
    model._kmeans = mock_kmeans
    model._loaded = True

    score, _ = model.predict({})
    assert 0 <= score <= 100
