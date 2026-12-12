"""RQ4 Benchmark: Compare NaiveBayesScratch, LogisticRegression, DecisionTree, RandomForest, XGBoost."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.machine_learning.features import WEEKLY_FEATURE_COLUMNS
from src.machine_learning.xgboost_model import build_baseline_models

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"


def run_ml_benchmark() -> pd.DataFrame:
    """Train on train.csv and evaluate all 5 models on independent test.csv."""
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    test_df = pd.read_csv(PROC_DIR / "test.csv")

    x_train = train_df[WEEKLY_FEATURE_COLUMNS].to_numpy()
    y_train = train_df["overload_label"].to_numpy(dtype=np.int64)
    x_test = test_df[WEEKLY_FEATURE_COLUMNS].to_numpy()
    y_test = test_df["overload_label"].to_numpy(dtype=np.int64)

    rows = []
    for name, model in build_baseline_models().items():
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        train_sec = time.perf_counter() - t0
        if name == "XGBoost":
            probs = model.predict_proba(x_test)
            preds = np.where(probs[:, 2] >= 0.30, 2, np.argmax(probs[:, :2], axis=1))
        else:
            preds = model.predict(x_test)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        recalls = recall_score(y_test, preds, labels=[0, 1, 2], average=None, zero_division=0)
        rows.append(
            {
                "model": name,
                "accuracy": round(float(acc), 4),
                "macro_f1": round(float(macro_f1), 4),
                "recall_high_class_2": round(float(recalls[2]), 4),
                "train_time_s": round(train_sec, 3),
            }
        )

    res_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    res_df.to_csv(PROC_DIR / "ml_benchmark.csv", index=False)
    return res_df


if __name__ == "__main__":
    print(run_ml_benchmark().to_string(index=False))
