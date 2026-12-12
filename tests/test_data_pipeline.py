"""Tests for synthetic dataset generation and leak-free preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.generate_dataset import main as generate_main
from scripts.preprocess_data import main as preprocess_main
from src.machine_learning.features import WEEKLY_FEATURE_COLUMNS

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_generated_datasets_and_splits() -> None:
    """Verify 3,000 weekly samples, 20 features, 3 labels, zero student leakage, and 50 CP-SAT JSONs."""
    generate_main()
    preprocess_main()

    weekly = pd.read_csv(ROOT_DIR / "data" / "synthetic" / "weekly_features.csv")
    daily = pd.read_csv(ROOT_DIR / "data" / "synthetic" / "daily_features.csv")
    assert len(weekly) == 3000
    assert len(daily) == 21000
    for col in WEEKLY_FEATURE_COLUMNS:
        assert col in weekly.columns
    assert set(weekly["overload_label"].unique()) == {0, 1, 2}

    train = pd.read_csv(ROOT_DIR / "data" / "processed" / "train.csv")
    val = pd.read_csv(ROOT_DIR / "data" / "processed" / "validation.csv")
    test = pd.read_csv(ROOT_DIR / "data" / "processed" / "test.csv")
    assert len(train) == 2100
    assert len(val) == 450
    assert len(test) == 450

    tr_ids = set(train["student_id"])
    va_ids = set(val["student_id"])
    te_ids = set(test["student_id"])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)

    cpsat_files = list((ROOT_DIR / "data" / "benchmarks" / "cpsat_instances").glob("SC_*.json"))
    assert len(cpsat_files) == 50
    sc01 = json.loads(cpsat_files[0].read_text(encoding="utf-8"))
    assert "staff" in sc01 and "min_rest_hours" in sc01
