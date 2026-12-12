"""Preprocess weekly_features.csv into leak-free Group Split (140/30/30) and Time Split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SYN_PATH = ROOT_DIR / "data" / "synthetic" / "weekly_features.csv"
PROC_DIR = ROOT_DIR / "data" / "processed"
SEED = 42


def split_by_student_group(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 200 students into 140 train / 30 validation / 30 test with zero student leakage."""
    students = np.array(sorted(df["student_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(students)

    n_total = len(students)
    n_train = int(round(n_total * 0.70))
    n_val = int(round(n_total * 0.15))

    train_ids = set(students[:n_train])
    val_ids = set(students[n_train : n_train + n_val])
    test_ids = set(students[n_train + n_val :])

    return (
        df[df["student_id"].isin(train_ids)].reset_index(drop=True),
        df[df["student_id"].isin(val_ids)].reset_index(drop=True),
        df[df["student_id"].isin(test_ids)].reset_index(drop=True),
    )


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Temporal split: weeks 1-10 train, 11-12 validation, 13-15 test."""
    return (
        df[df["week"] <= 10].reset_index(drop=True),
        df[(df["week"] >= 11) & (df["week"] <= 12)].reset_index(drop=True),
        df[df["week"] >= 13].reset_index(drop=True),
    )


def main() -> None:
    """Create processed train/validation/test CSVs."""
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SYN_PATH)
    train_df, val_df, test_df = split_by_student_group(df)
    train_df.to_csv(PROC_DIR / "train.csv", index=False)
    val_df.to_csv(PROC_DIR / "validation.csv", index=False)
    test_df.to_csv(PROC_DIR / "test.csv", index=False)

    t_train, t_val, t_test = split_by_time(df)
    t_train.to_csv(PROC_DIR / "time_train.csv", index=False)
    t_val.to_csv(PROC_DIR / "time_validation.csv", index=False)
    t_test.to_csv(PROC_DIR / "time_test.csv", index=False)
    print(
        f"Group split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | "
        f"Time split: train={len(t_train)}, val={len(t_val)}, test={len(t_test)}"
    )


if __name__ == "__main__":
    main()
