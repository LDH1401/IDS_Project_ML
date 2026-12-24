"""Hàm đánh giá chung cho mọi mô hình và mọi kịch bản.  Phụ trách: B (B3)

Không dùng Accuracy làm thước đo chính (kế hoạch mục 4.1).
Nhãn "unknown" của hệ lai được tính là một cảnh báo (tức là "không phải Benign").

Định nghĩa (y_true, y_pred là nhãn nhị phân label_bin hoặc họ tấn công label_family):
- Cảnh báo: mọi dự đoán khác Benign, gồm cả "unknown".
- detection_rate (DR): tỉ lệ flow tấn công bị cảnh báo, không cần đoán đúng họ.
- fpr: tỉ lệ flow Benign bị cảnh báo nhầm.
- macro_f1: trung bình F1 của các lớp có trong y_true. "unknown" không phải một lớp: flow tấn công bị
  đoán "unknown" được tính là đoán sai họ.
- per_class[lớp]: precision, recall, f1, support, và alert_rate = tỉ lệ flow của lớp đó bị cảnh báo.
  Với Benign, alert_rate chính là FPR. Với họ bị giấu ở S3, alert_rate là tỉ lệ bắt được tấn công zero-day.
- pr_auc: average precision của lớp "tấn công" theo score (điểm càng cao càng nghi ngờ). Điểm ngẫu nhiên cho giá trị
  bằng tỉ lệ tấn công của tập test, nên không so thẳng được giữa hai tập test có tỉ lệ tấn công khác nhau.
- roc_auc: diện tích dưới đường ROC theo score; điểm ngẫu nhiên luôn cho 0,5, dùng để so giữa các mạng (C8).
- fpr_at_dr95: FPR nhỏ nhất khi chọn ngưỡng của score sao cho DR ≥ 95%.
Chỉ số không xác định (ví dụ FPR khi tập test không có Benign) được trả về NaN.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_fscore_support, roc_curve

from src import config


def evaluate(y_true, y_pred, score=None, benign_label=None) -> dict:
    """Trả về dict các thước đo.  (B3)

    benign_label=None: tự suy ra, 0 nếu nhãn là số (label_bin), "benign" nếu nhãn là chuỗi (label_family).
    score: điểm "là tấn công" (càng cao càng nghi ngờ); nếu có thì tính thêm PR-AUC và FPR tại DR 95%.

    Các khoá:
        n_samples, n_attack, n_benign, macro_f1, detection_rate, fpr,
        per_class ({lớp: {precision, recall, f1, support, alert_rate}}, khoá là chuỗi),
        pr_auc, roc_auc, fpr_at_dr95 (chỉ khi có score)
    Mọi giá trị là số Python thường, nên ghi thẳng được bằng tracking.log_experiment.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError(f"y_true và y_pred phải là mảng 1 chiều cùng độ dài, nhận được {y_true.shape} và {y_pred.shape}")
    benign = _resolve_benign(y_true, y_pred, benign_label)
    is_attack = y_true != benign
    alert = y_pred != benign

    labels = np.unique(y_true)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        str(lab): {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s),
                   "alert_rate": float(alert[y_true == lab].mean())}
        for lab, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
    metrics = {
        "n_samples": int(len(y_true)),
        "n_attack": int(is_attack.sum()),
        "n_benign": int((~is_attack).sum()),
        "macro_f1": float(f1.mean()),
        "detection_rate": _mean(alert[is_attack]),
        "fpr": _mean(alert[~is_attack]),
        "per_class": per_class,
    }
    if score is not None:
        score = _check_score(score, len(y_true))
        if is_attack.any() and (~is_attack).any():
            curve = _roc(is_attack, score)                  # một lần sắp xếp cho cả hai thước đo dưới
            metrics.update(pr_auc=float(average_precision_score(is_attack, score)),
                           roc_auc=float(auc(*curve)), fpr_at_dr95=_fpr_at(*curve, 0.95))
        else:
            metrics.update(pr_auc=float("nan"), roc_auc=float("nan"), fpr_at_dr95=float("nan"))
    return metrics


def detection_rate(y_true, y_pred, benign_label=None) -> float:
    """Tỉ lệ flow tấn công bị cảnh báo (dự đoán khác Benign).  (B3)"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    benign = _resolve_benign(y_true, y_pred, benign_label)
    return _mean(y_pred[y_true != benign] != benign)


def false_positive_rate(y_true, y_pred, benign_label=None) -> float:
    """Tỉ lệ flow Benign bị cảnh báo nhầm.  (B3)"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    benign = _resolve_benign(y_true, y_pred, benign_label)
    return _mean(y_pred[y_true == benign] != benign)


def fpr_at_detection_rate(y_is_attack: np.ndarray, score: np.ndarray, target_dr: float = 0.95) -> float:
    """FPR nhỏ nhất đạt được khi chọn ngưỡng sao cho Detection Rate ≥ target_dr.  (B3)

    Cảnh báo khi score ≥ ngưỡng (đường ROC: xem _roc).
    """
    if not 0 < target_dr <= 1:
        raise ValueError(f"target_dr phải trong (0, 1], nhận được {target_dr}")
    y = np.asarray(y_is_attack).astype(bool)
    score = _check_score(score, len(y))
    if not (y.any() and (~y).any()):
        return float("nan")
    return _fpr_at(*_roc(y, score), target_dr)


# ------------------------------------------------------------------ hàm phụ
def _roc(is_attack: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) ở mọi ngưỡng. drop_intermediate=False: nếu để mặc định, sklearn bỏ các điểm ROC nằm thẳng hàng và
    có thể bỏ đúng điểm đầu tiên đạt Detection Rate cần tìm, làm FPR bị tính cao hơn."""
    fpr, tpr, _ = roc_curve(is_attack, score, drop_intermediate=False)
    return fpr, tpr


def _fpr_at(fpr: np.ndarray, tpr: np.ndarray, target_dr: float) -> float:
    return float(fpr[np.searchsorted(tpr, target_dr, side="left")])     # tpr tăng dần, kết thúc ở 1


def _resolve_benign(y_true: np.ndarray, y_pred: np.ndarray, benign_label):
    if benign_label is None:
        benign_label = 0 if y_true.dtype.kind in "biuf" else config.BENIGN
    if len(y_true) and not ((y_true == benign_label).any() or (y_pred == benign_label).any()):
        warnings.warn(f"Không có nhãn Benign {benign_label!r} trong y_true lẫn y_pred: kiểm tra lại benign_label",
                      stacklevel=3)
    return benign_label


def _check_score(score, n: int) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    if score.shape != (n,):
        raise ValueError(f"score phải có {n} phần tử, nhận được dạng {score.shape}")
    if np.isnan(score).any():
        raise ValueError("score có giá trị NaN")
    return score


def _mean(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")
