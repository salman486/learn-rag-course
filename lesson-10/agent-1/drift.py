"""Embedding-space drift detector.

Picture a weather station tracking the average temperature in a town. The station
took years of readings to build a "normal" baseline. If the rolling 7-day average
suddenly jumps 15 degrees above that baseline, something changed — maybe the
sensor broke, maybe the climate shifted. Either way, you investigate.

Drift detection is the same idea for query embeddings. The corpus centroid
(the mean of all chunk embeddings) is the "normal" — it represents the topics
the system was DESIGNED for. The rolling window of incoming queries is the
recent reading. When divergence (cosine distance between the two centroids)
crosses a threshold AND we have enough samples, we alert.

Single bad queries don't trip this. Distribution shift over time does.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class DriftDetector:
    """Centroid-vs-centroid divergence over a rolling window."""

    def __init__(
        self,
        reference_embeddings: np.ndarray,
        threshold: float = 0.25,
        window_size: int = 50,
        warmup: int = 20,
    ):
        if reference_embeddings.ndim != 2:
            raise ValueError("reference_embeddings must be a 2D array (n_samples, dim)")
        if reference_embeddings.shape[0] == 0:
            raise ValueError("reference_embeddings cannot be empty")
        self.reference_centroid = reference_embeddings.mean(axis=0)
        self.reference_variance = float(reference_embeddings.var())
        self.threshold = threshold
        self.window_size = window_size
        self.warmup = warmup
        self._window: deque[np.ndarray] = deque(maxlen=window_size)
        self._all_observations: int = 0

    def observe(self, query_embedding) -> None:
        """Append a new query embedding to the rolling window."""
        emb = np.asarray(query_embedding, dtype=np.float64)
        if emb.ndim != 1:
            emb = emb.reshape(-1)
        if emb.shape[0] != self.reference_centroid.shape[0]:
            raise ValueError(
                f"embedding dim {emb.shape[0]} != reference dim {self.reference_centroid.shape[0]}"
            )
        self._window.append(emb)
        self._all_observations += 1

    def _window_centroid(self) -> np.ndarray | None:
        if not self._window:
            return None
        return np.stack(list(self._window), axis=0).mean(axis=0)

    def divergence(self) -> float:
        """Cosine distance between rolling-window centroid and reference centroid.

        0.0 = identical direction. ~1.0 = opposite direction. Returns 0.0 if no observations.
        """
        wc = self._window_centroid()
        if wc is None:
            return 0.0
        a = wc
        b = self.reference_centroid
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
        cos_sim = float(np.dot(a, b) / denom)
        return 1.0 - cos_sim

    def should_alert(self) -> bool:
        """True only if we're past warmup AND divergence exceeds threshold."""
        if len(self._window) < self.warmup:
            return False
        return self.divergence() > self.threshold

    def snapshot(self) -> dict:
        return {
            "window_size": len(self._window),
            "warmup": self.warmup,
            "threshold": self.threshold,
            "divergence": self.divergence(),
            "alerting": self.should_alert(),
            "total_observations": self._all_observations,
        }
