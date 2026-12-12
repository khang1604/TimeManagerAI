"""From-scratch Gaussian Naive Bayes classifier using NumPy (no sklearn estimator)."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayesScratch:
    """Gaussian Naive Bayes using log-probabilities and variance smoothing."""

    def __init__(self, var_smoothing: float = 1e-6) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> GaussianNaiveBayesScratch:
        """Fit per-class priors, means, and smoothed variances."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        n_features = x_arr.shape[1]

        self.means_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.vars_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.log_priors_ = np.zeros(n_classes, dtype=np.float64)

        eps = self.var_smoothing * float(np.var(x_arr, axis=0).max() + 1e-12)
        for idx, cls in enumerate(self.classes_):
            x_c = x_arr[y_arr == cls]
            self.means_[idx] = np.mean(x_c, axis=0)
            self.vars_[idx] = np.var(x_c, axis=0) + eps
            self.log_priors_[idx] = np.log(len(x_c) / len(x_arr))
        return self

    def _joint_log_likelihood(self, x: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.means_ is None or self.vars_ is None or self.log_priors_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        x_arr = np.asarray(x, dtype=np.float64)
        jll = np.zeros((x_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for idx in range(len(self.classes_)):
            mean = self.means_[idx]
            var = self.vars_[idx]
            log_likelihood = -0.5 * np.sum(
                np.log(2.0 * np.pi * var) + ((x_arr - mean) ** 2) / var,
                axis=1,
            )
            jll[:, idx] = self.log_priors_[idx] + log_likelihood
        return jll

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return normalized class probabilities using log-sum-exp."""
        jll = self._joint_log_likelihood(x)
        max_jll = np.max(jll, axis=1, keepdims=True)
        exp_jll = np.exp(jll - max_jll)
        return exp_jll / np.sum(exp_jll, axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predicted class labels."""
        if self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        jll = self._joint_log_likelihood(x)
        return self.classes_[np.argmax(jll, axis=1)]
