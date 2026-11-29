"""Bộ phát hiện bất thường; chỉ train trên flow Benign, chạy SAU bộ phân loại trong hệ lai.  Phụ trách: B (B5)

Quy ước: điểm bất thường càng CAO càng bất thường. Lưu ý score_samples của sklearn ngược lại
(cao = bình thường), nên phải đổi dấu trong anomaly_score.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator

from src import config

MODEL_NAMES = ("iforest", "ocsvm", "lof", "kmeans")


def make_detector(name: str, seed: int = config.RANDOM_STATE):
    """Trả về Pipeline CHƯA fit: build_preprocessor(kind="distance") + detector.  (B5)

    - ocsvm: chỉ train trên 20–50 nghìn flow Benign (hoặc SGDOneClassSVM + Nystroem).
    - lof: LocalOutlierFactor(novelty=True).
    - kmeans: dùng KMeansDetector bên dưới.
    """
    raise NotImplementedError("B5: make_detector")


class KMeansDetector(BaseEstimator):
    """Điểm bất thường = khoảng cách tới tâm cụm gần nhất.  (B5)"""

    def __init__(self, n_clusters: int = 8, random_state: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        raise NotImplementedError("B5: KMeansDetector.fit")

    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −khoảng cách."""
        raise NotImplementedError("B5: KMeansDetector.score_samples")


def anomaly_score(detector, X) -> np.ndarray:
    """Điểm bất thường (càng cao càng bất thường) cho mọi loại detector ở trên.  (B5)"""
    raise NotImplementedError("B5: anomaly_score")
