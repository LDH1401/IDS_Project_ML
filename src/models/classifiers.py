"""Bộ phân loại có giám sát; chạy TRƯỚC trong hệ lai.  Phụ trách: A (A6–A8)

Thư viện nặng (xgboost, optuna, imblearn) import bên trong hàm để module nhẹ khi chưa cần.
"""
from __future__ import annotations

import numpy as np

from src import config

MODEL_NAMES = ("lr", "nb", "knn", "dt", "svm", "rf", "xgb")
IMBALANCE_OPTIONS = ("none", "class_weight", "undersample", "smote")


def make_classifier(name: str, imbalance: str = "class_weight", seed: int = config.RANDOM_STATE):
    """Trả về Pipeline CHƯA fit: tiền xử lý + (bước xử lý mất cân bằng) + mô hình.  (A6, A7)

    - Tiền xử lý: preprocessing.build_preprocessor(kind="tree") cho dt, rf, xgb;
      kind="distance" cho lr, nb, knn, svm.
    - imbalance thuộc IMBALANCE_OPTIONS; SMOTE và undersample phải nằm TRONG Pipeline của imblearn.
    - svm: LinearSVC, hoặc Nystroem + LinearSVC; chỉ train trên tập con (xem script 03).
    """
    raise NotImplementedError("A6: make_classifier")


def attack_score(model, X) -> np.ndarray:
    """Điểm "là tấn công" của mỗi flow, dùng cho PR-AUC và FPR tại DR 95%.  (A6)

    Gợi ý: 1 - P(benign) với mô hình có predict_proba; decision_function với LinearSVC.
    """
    raise NotImplementedError("A6: attack_score")


def tune(name: str, X, y, n_trials: int = 50, seed: int = config.RANDOM_STATE) -> dict:
    """Optuna + Stratified 5-fold, tối ưu macro-F1. Trả về tham số tốt nhất.  (A8)"""
    raise NotImplementedError("A8: tune")
