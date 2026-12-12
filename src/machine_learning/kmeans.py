"""From-scratch K-Means clustering using NumPy with train-only standardization."""

from __future__ import annotations

import numpy as np


class KMeansScratch:
    """Lloyd's K-Means clustering with internal z-score normalization."""

    def __init__(self, n_clusters: int = 3, max_iters: int = 100, seed: int = 42) -> None:
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None
        self.inertia_: float = 0.0

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("KMeansScratch must be fitted first.")
        return (x - self.mean_) / self.std_

    def fit(self, x: np.ndarray) -> KMeansScratch:
        """Fit standardization stats and cluster centroids on training data."""
        x_arr = np.asarray(x, dtype=np.float64)
        self.mean_ = np.mean(x_arr, axis=0)
        self.std_ = np.where(np.std(x_arr, axis=0) > 1e-8, np.std(x_arr, axis=0), 1.0)
        x_norm = self._standardize(x_arr)

        rng = np.random.default_rng(self.seed)
        init_idx = rng.choice(len(x_norm), size=self.n_clusters, replace=False)
        centroids = x_norm[init_idx].copy()

        for _ in range(self.max_iters):
            dists = np.linalg.norm(x_norm[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                members = x_norm[labels == k]
                if len(members) > 0:
                    new_centroids[k] = np.mean(members, axis=0)
            if np.allclose(centroids, new_centroids, atol=1e-5):
                centroids = new_centroids
                break
            centroids = new_centroids

        self.centroids_ = centroids
        final_dists = np.linalg.norm(x_norm[:, None, :] - centroids[None, :, :], axis=2)
        self.inertia_ = float(np.sum(np.min(final_dists, axis=1) ** 2))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Assign each sample to its nearest centroid."""
        if self.centroids_ is None:
            raise RuntimeError("KMeansScratch must be fitted first.")
        x_norm = self._standardize(np.asarray(x, dtype=np.float64))
        dists = np.linalg.norm(x_norm[:, None, :] - self.centroids_[None, :, :], axis=2)
        return np.argmin(dists, axis=1)
