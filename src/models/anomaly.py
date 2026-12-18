"""Bộ phát hiện bất thường; chỉ train trên flow Benign, chạy SAU bộ phân loại trong hệ lai.  Phụ trách: B (B5)

Quy ước: điểm bất thường càng CAO càng bất thường. Lưu ý score_samples của sklearn ngược lại
(cao = bình thường), nên phải đổi dấu trong anomaly_score.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src import config, preprocessing

MODEL_NAMES = ("iforest", "ocsvm", "lof", "kmeans")


class _SubsampleScoreWrapper(BaseEstimator):
    """Bọc estimator tốn O(n^2) khi fit (như LOF) để lấy mẫu xác định và chấm điểm theo lô."""

    def __init__(
        self,
        estimator,
        max_samples: int = 10_000,
        batch_size: int = 25_000,
        random_state: int = config.RANDOM_STATE,
    ):
        self.estimator = estimator
        self.max_samples = max_samples
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            raise ValueError("Không thể fit bộ phát hiện bất thường trên tập rỗng")
        if len(X_arr) > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = np.sort(rng.choice(len(X_arr), size=self.max_samples, replace=False))
            X_fit = X_arr[idx]
        else:
            X_fit = X_arr

        est = clone(self.estimator)
        if isinstance(est, LocalOutlierFactor) and est.n_neighbors >= len(X_fit):
            est.set_params(n_neighbors=max(1, len(X_fit) - 1))
        est.fit(X_fit)
        self.estimator_ = est
        return self

    def score_samples(self, X) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            return np.empty(0, dtype=float)
        scorer = (
            self.estimator_.score_samples
            if hasattr(self.estimator_, "score_samples")
            else self.estimator_.decision_function
        )
        chunks = [scorer(X_arr[i : i + self.batch_size]) for i in range(0, len(X_arr), self.batch_size)]
        return np.concatenate(chunks).astype(float, copy=False)


class KMeansDetector(BaseEstimator):
    """Điểm bất thường = khoảng cách tới tâm cụm gần nhất.  (B5)"""

    def __init__(self, n_clusters: int = 8, random_state: int = config.RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            raise ValueError("Không thể fit KMeansDetector trên tập rỗng")
        k = min(self.n_clusters, len(X_arr))
        if len(X_arr) <= 20_000:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
        else:
            km = MiniBatchKMeans(n_clusters=k, random_state=self.random_state, batch_size=4096, n_init="auto")
        km.fit(X_arr)
        self.kmeans_ = km
        return self

    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −khoảng cách."""
        check_is_fitted(self, "kmeans_")
        X_arr = np.asarray(X, dtype=np.float32)
        if len(X_arr) == 0:
            return np.empty(0, dtype=float)
        batch_size = 50_000
        dists = [self.kmeans_.transform(X_arr[i : i + batch_size]).min(axis=1) for i in range(0, len(X_arr), batch_size)]
        return -np.concatenate(dists).astype(float, copy=False)


def make_detector(name: str, seed: int = config.RANDOM_STATE) -> Pipeline:
    """Trả về Pipeline CHƯA fit: build_preprocessor(kind="distance") + detector.  (B5)

    - iforest: Isolation Forest (200 cây, max_samples=256).
    - ocsvm: Nystroem (RBF) + SGDOneClassSVM chạy tuyến tính trên hàng trăm nghìn flow.
    - lof: LocalOutlierFactor(novelty=True) qua wrapper lấy mẫu 10.000 flow Benign và chấm điểm theo lô.
    - kmeans: KMeansDetector (khoảng cách Euclid tới tâm cụm gần nhất).
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"detector phải là một trong {MODEL_NAMES}, nhận được {name!r}")

    pre = preprocessing.build_preprocessor(kind="distance", seed=seed)
    if name == "iforest":
        det = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1)
    elif name == "ocsvm":
        det = Pipeline([
            ("nystroem", Nystroem(kernel="rbf", n_components=300, random_state=seed)),
            ("sgd_ocsvm", SGDOneClassSVM(nu=0.05, random_state=seed)),
        ])
    elif name == "lof":
        det = _SubsampleScoreWrapper(
            LocalOutlierFactor(n_neighbors=20, novelty=True, algorithm="brute", metric="euclidean", n_jobs=-1),
            max_samples=10_000,
            batch_size=25_000,
            random_state=seed,
        )
    else:
        det = KMeansDetector(n_clusters=8, random_state=seed)

    return Pipeline([("preprocess", pre), ("detector", det)])


def anomaly_score(detector, X) -> np.ndarray:
    """Điểm bất thường (càng cao càng bất thường) cho mọi loại detector ở trên.  (B5)"""
    if hasattr(detector, "score_samples"):
        raw = detector.score_samples(X)
    elif hasattr(detector, "decision_function"):
        raw = detector.decision_function(X)
    else:
        raise TypeError("detector phải cài score_samples hoặc decision_function")

    scores = -np.asarray(raw, dtype=float)
    if scores.ndim != 1:
        raise ValueError(f"anomaly_score phải là mảng 1 chiều, nhận được dạng {scores.shape}")
    if np.isnan(scores).any():
        raise ValueError("anomaly_score chứa giá trị NaN")
    return scores
