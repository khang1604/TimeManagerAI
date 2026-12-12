"""Global Feature Importance and local SHAP TreeExplainer utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.perception.schemas import ShapFactor


def get_global_feature_importance(
    model: XGBClassifier,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Return sorted (feature_name, importance) pairs from trained XGBoost."""
    importances = model.feature_importances_
    pairs = [(name, round(float(imp), 4)) for name, imp in zip(feature_names, importances)]
    return sorted(pairs, key=lambda x: x[1], reverse=True)


def explain_instance_shap(
    model: XGBClassifier,
    row_df: pd.DataFrame,
    predicted_class: int,
    top_k: int = 3,
) -> list[ShapFactor]:
    """Compute top-K local SHAP contributions for the predicted risk class."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(row_df)

    # Handle shap output shapes: list[array] or 3D ndarray (n_samples, n_features, n_classes)
    if isinstance(shap_values, list):
        class_vals = np.asarray(shap_values[predicted_class])[0]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            class_vals = arr[0, :, predicted_class]
        else:
            class_vals = arr[0]

    factors: list[ShapFactor] = []
    for col, val, s_val in zip(row_df.columns, row_df.iloc[0].values, class_vals):
        factors.append(
            ShapFactor(
                feature=str(col),
                value=round(float(val), 4),
                shap_value=round(float(s_val), 4),
            )
        )
    factors.sort(key=lambda f: abs(f.shap_value), reverse=True)
    return factors[:top_k]
