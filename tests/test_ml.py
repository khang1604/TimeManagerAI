"""Unit tests for self-implemented Naive Bayes, K-Means, XGBoost, and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.machine_learning.explain import explain_instance_shap, get_global_feature_importance
from src.machine_learning.features import WEEKLY_FEATURE_COLUMNS
from src.machine_learning.kmeans import KMeansScratch
from src.machine_learning.naive_bayes import GaussianNaiveBayesScratch
from src.machine_learning.train import train_and_save_all
from src.machine_learning.xgboost_model import build_xgboost_classifier


def test_naive_bayes_and_kmeans_scratch() -> None:
    """Verify from-scratch GaussianNB and KMeans on separable synthetic data."""
    rng = np.random.default_rng(7)
    x0 = rng.normal(0.0, 0.4, size=(40, 4))
    x1 = rng.normal(4.0, 0.4, size=(40, 4))
    x2 = rng.normal(8.0, 0.4, size=(40, 4))
    x = np.vstack([x0, x1, x2])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)

    nb = GaussianNaiveBayesScratch().fit(x, y)
    preds = nb.predict(x)
    assert float(np.mean(preds == y)) > 0.95
    probs = nb.predict_proba(x)
    assert np.allclose(probs.sum(axis=1), 1.0)

    km = KMeansScratch(n_clusters=3, seed=7).fit(x)
    clusters = km.predict(x)
    assert len(set(clusters.tolist())) == 3
    assert km.inertia_ > 0


def test_xgboost_training_and_shap_explanation() -> None:
    """Train XGBoost on processed split and verify SHAP top-3 factors."""
    paths = train_and_save_all()
    assert paths["xgboost"].exists()

    test_df = pd.read_csv("data/processed/test.csv")
    x_test = test_df[WEEKLY_FEATURE_COLUMNS]
    model = build_xgboost_classifier()
    model.load_model(paths["xgboost"])

    pred_cls = int(model.predict(x_test.iloc[[0]])[0])
    factors = explain_instance_shap(model, x_test.iloc[[0]], predicted_class=pred_cls, top_k=3)
    assert len(factors) == 3
    imp = get_global_feature_importance(model, WEEKLY_FEATURE_COLUMNS)
    assert len(imp) == len(WEEKLY_FEATURE_COLUMNS)
