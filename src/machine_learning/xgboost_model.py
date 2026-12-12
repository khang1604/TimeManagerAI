"""XGBoost 3-class overload predictor and baseline sklearn models (RQ4)."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.machine_learning.naive_bayes import GaussianNaiveBayesScratch


def build_xgboost_classifier(seed: int = 42) -> XGBClassifier:
    """Create 3-class XGBoost classifier tuned for tabular weekly features."""
    return XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )


def build_baseline_models(seed: int = 42) -> dict[str, Any]:
    """Return all 5 benchmark models required by the proposal (RQ4)."""
    return {
        "NaiveBayesScratch": GaussianNaiveBayesScratch(),
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=-1),
        "XGBoost": build_xgboost_classifier(seed=seed),
    }
