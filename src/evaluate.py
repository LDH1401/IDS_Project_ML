"""Hàm đánh giá chung cho mọi mô hình và mọi kịch bản.  Phụ trách: B (B3)

Không dùng Accuracy làm thước đo chính (kế hoạch mục 4.1).
Nhãn "unknown" của hệ lai được tính là một cảnh báo (tức là "không phải Benign").
"""
from __future__ import annotations

import numpy as np


def evaluate(y_true, y_pred, score=None, benign_label=None) -> dict:
    """Trả về dict các thước đo.  (B3)

    benign_label=None: tự suy ra, 0 nếu nhãn là số (label_bin), "benign" nếu nhãn là chuỗi (label_family).
    score: điểm "là tấn công" (càng cao càng nghi ngờ); nếu có thì tính thêm PR-AUC và FPR tại DR 95%.

    Các khoá cần có:
        n_samples, macro_f1, per_class (precision/recall/f1 theo lớp),
        detection_rate (recall của mọi lớp tấn công gộp lại), fpr (trên flow Benign),
        pr_auc, fpr_at_dr95 (khi có score)
    """
    raise NotImplementedError("B3: evaluate")


def detection_rate(y_true, y_pred, benign_label=None) -> float:
    """Tỉ lệ flow tấn công bị cảnh báo (dự đoán khác Benign).  (B3)"""
    raise NotImplementedError("B3: detection_rate")


def false_positive_rate(y_true, y_pred, benign_label=None) -> float:
    """Tỉ lệ flow Benign bị cảnh báo nhầm.  (B3)"""
    raise NotImplementedError("B3: false_positive_rate")


def fpr_at_detection_rate(y_is_attack: np.ndarray, score: np.ndarray, target_dr: float = 0.95) -> float:
    """FPR nhỏ nhất đạt được khi chọn ngưỡng sao cho Detection Rate ≥ target_dr.  (B3)

    Gợi ý: sklearn.metrics.roc_curve, lấy fpr đầu tiên có tpr ≥ target_dr.
    """
    raise NotImplementedError("B3: fpr_at_detection_rate")
