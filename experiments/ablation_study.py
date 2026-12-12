"""RQ5 Ablation Study (EXP01-EXP05): impact of cumulative 3/7-day features on XGBoost."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.machine_learning.xgboost_model import build_xgboost_classifier

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed"

EXP_GROUPS: dict[str, list[str]] = {
    "EXP01_Hours": ["study_hours_week", "work_hours_week", "total_active_hours"],
    "EXP02_Difficulty": ["heavy_study_ratio", "heavy_course_count"],
    "EXP03_RestTravel": [
        "short_gap_count",
        "min_gap_minutes",
        "rest_deficit_minutes",
        "travel_minutes_week",
        "late_shift_count",
        "long_day_count",
        "max_daily_hours",
        "consecutive_active_days",
        "rest_days",
    ],
    "EXP04_Deadlines": ["deadline_count", "deadlines_next_48h"],
    "EXP05_RollingTemporal": [
        "rolling_3d_hours",
        "rolling_7d_hours",
        "prev_week_hours",
        "weekly_load_change",
    ],
}


def run_ablation_study() -> pd.DataFrame:
    """Incrementally add feature groups EXP01 -> EXP05 and evaluate XGBoost on test.csv."""
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    test_df = pd.read_csv(PROC_DIR / "test.csv")
    y_train = train_df["overload_label"].to_numpy(dtype=np.int64)
    y_test = test_df["overload_label"].to_numpy(dtype=np.int64)

    cols: list[str] = []
    rows = []
    for exp_name, group_cols in EXP_GROUPS.items():
        cols.extend(group_cols)
        model = build_xgboost_classifier()
        model.fit(train_df[cols], y_train)
        preds = model.predict(test_df[cols])
        recalls = recall_score(y_test, preds, labels=[0, 1, 2], average=None, zero_division=0)
        rows.append(
            {
                "experiment": exp_name,
                "num_features": len(cols),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
                "recall_high_class_2": round(float(recalls[2]), 4),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROC_DIR / "ablation_study.csv", index=False)
    return out_df


if __name__ == "__main__":
    print(run_ablation_study().to_string(index=False))
