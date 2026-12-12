"""Training entrypoint for XGBoost, Naive Bayes, and K-Means models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.machine_learning.features import WEEKLY_FEATURE_COLUMNS
from src.machine_learning.kmeans import KMeansScratch
from src.machine_learning.naive_bayes import GaussianNaiveBayesScratch
from src.machine_learning.xgboost_model import build_xgboost_classifier

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"


def train_and_save_all() -> dict[str, Path]:
    """Train XGBoost, NaiveBayesScratch, and KMeansScratch on data/processed/train.csv."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    x_train = train_df[WEEKLY_FEATURE_COLUMNS]
    y_train = train_df["overload_label"].to_numpy(dtype=np.int64)

    xgb_model = build_xgboost_classifier()
    xgb_model.fit(x_train, y_train)
    xgb_path = MODELS_DIR / "xgboost_overload.json"
    xgb_model.save_model(xgb_path)

    nb_model = GaussianNaiveBayesScratch().fit(x_train.to_numpy(), y_train)
    nb_path = MODELS_DIR / "naive_bayes.npz"
    np.savez(
        nb_path,
        classes=nb_model.classes_,
        means=nb_model.means_,
        vars=nb_model.vars_,
        log_priors=nb_model.log_priors_,
    )

    km_model = KMeansScratch(n_clusters=3).fit(x_train.to_numpy())
    km_path = MODELS_DIR / "kmeans.npz"
    np.savez(
        km_path,
        mean=km_model.mean_,
        std=km_model.std_,
        centroids=km_model.centroids_,
    )
    return {"xgboost": xgb_path, "naive_bayes": nb_path, "kmeans": km_path}


if __name__ == "__main__":
    paths = train_and_save_all()
    print("Saved models:", {k: str(v) for k, v in paths.items()})
