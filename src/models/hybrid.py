"""Hệ lai: phân loại trước, phát hiện bất thường sau.  Phụ trách: B (B7, B13)

Sơ đồ: docs/hinh_de_tai_3/hinh2_he_lai_2_tang.png
"""
from __future__ import annotations

import numpy as np

from src import config


def combine(clf_pred: np.ndarray, anomaly_pvalue: np.ndarray, alpha: float = 0.01,
            benign_label=config.BENIGN, unknown_label=config.UNKNOWN) -> np.ndarray:
    """Quy tắc của hệ lai.  (B7)

    - clf_pred là một họ tấn công X                    → X       (cảnh báo có tên)
    - clf_pred là benign_label và anomaly_pvalue ≤ alpha → unknown_label (cảnh báo "chưa xác định")
    - còn lại                                           → benign_label
    Bộ phát hiện bất thường chỉ THÊM cảnh báo, không bao giờ xoá cảnh báo của bộ phân loại.
    Ở S4 (nhãn nhị phân): gọi với benign_label=0, unknown_label=1.
    """
    raise NotImplementedError("B7: combine")


def combine_filter_first(clf_pred: np.ndarray, anomaly_pvalue: np.ndarray, alpha: float = 0.01,
                         benign_label=config.BENIGN, unknown_label=config.UNKNOWN) -> np.ndarray:
    """(Tuỳ chọn) Cách xếp ngược lại để so sánh: chỉ flow bị coi là bất thường mới được cảnh báo.  (B13)

    - anomaly_pvalue > alpha               → benign_label (bị lọc bỏ, bộ phân loại không được xét)
    - bất thường, bộ phân loại nói X        → X
    - bất thường, bộ phân loại nói Benign   → unknown_label
    """
    raise NotImplementedError("B13: combine_filter_first")
