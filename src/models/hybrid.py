"""Hệ lai: phân loại trước, phát hiện bất thường sau.  Phụ trách: B (B7, B13)

Sơ đồ: docs/hinh_de_tai_3/hinh2_he_lai_2_tang.png
"""
from __future__ import annotations

import numpy as np

from src import config


def _validate_hybrid_inputs(clf_pred, anomaly_pvalue, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha phải trong (0, 1], nhận được {alpha}")
    pred = np.asarray(clf_pred)
    pval = np.asarray(anomaly_pvalue, dtype=float)
    if pred.ndim != 1 or pval.ndim != 1 or pred.shape != pval.shape:
        raise ValueError(
            f"clf_pred và anomaly_pvalue phải là mảng 1 chiều cùng độ dài, nhận được {pred.shape} và {pval.shape}"
        )
    if np.isnan(pval).any():
        raise ValueError("anomaly_pvalue không được chứa giá trị NaN")
    return pred, pval


def combine(clf_pred: np.ndarray, anomaly_pvalue: np.ndarray, alpha: float = 0.01,
            benign_label=config.BENIGN, unknown_label=config.UNKNOWN) -> np.ndarray:
    """Quy tắc của hệ lai.  (B7)

    - clf_pred là một họ tấn công X                    → X       (cảnh báo có tên)
    - clf_pred là benign_label và anomaly_pvalue ≤ alpha → unknown_label (cảnh báo "chưa xác định")
    - còn lại                                           → benign_label
    Bộ phát hiện bất thường chỉ THÊM cảnh báo, không bao giờ xoá cảnh báo của bộ phân loại.
    Ở S4 (nhãn nhị phân): gọi với benign_label=0, unknown_label=1.
    """
    pred, pval = _validate_hybrid_inputs(clf_pred, anomaly_pvalue, alpha)
    if pred.dtype.kind in "biuf" and isinstance(unknown_label, (int, np.integer)):
        out = pred.copy()
    else:
        out = pred.astype(object, copy=True)

    rescue_mask = (pred == benign_label) & (pval <= alpha)
    out[rescue_mask] = unknown_label
    return out


def combine_filter_first(clf_pred: np.ndarray, anomaly_pvalue: np.ndarray, alpha: float = 0.01,
                         benign_label=config.BENIGN, unknown_label=config.UNKNOWN) -> np.ndarray:
    """(Tuỳ chọn) Cách xếp ngược lại để so sánh: chỉ flow bị coi là bất thường mới được cảnh báo.  (B13)

    - anomaly_pvalue > alpha               → benign_label (bị lọc bỏ, bộ phân loại không được xét)
    - bất thường, bộ phân loại nói X        → X
    - bất thường, bộ phân loại nói Benign   → unknown_label
    """
    pred, pval = _validate_hybrid_inputs(clf_pred, anomaly_pvalue, alpha)
    is_int_labels = (
        pred.dtype.kind in "biuf"
        and isinstance(benign_label, (int, np.integer))
        and isinstance(unknown_label, (int, np.integer))
    )
    dtype = pred.dtype if is_int_labels else object
    out = np.full(pred.shape, benign_label, dtype=dtype)

    is_anom = pval <= alpha
    clf_attack = is_anom & (pred != benign_label)
    clf_benign = is_anom & (pred == benign_label)
    out[clf_attack] = pred[clf_attack]
    out[clf_benign] = unknown_label
    return out
