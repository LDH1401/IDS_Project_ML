"""Conformal anomaly detection: đặt ngưỡng cho bộ phát hiện bất thường có bảo đảm FPR ≤ α.  Phụ trách: B (B11)

Ý tưởng (kế hoạch mục 4.5): nếu traffic bình thường mới có cùng phân phối với tập hiệu chuẩn,
tỉ lệ báo động giả không vượt quá α. Cần kiểm chứng ở S1/S2 và chỉ ra đảm bảo này bị phá ở S4.
"""
from __future__ import annotations

import numpy as np


def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """p(x) = (1 + #{s_i ≥ s(x)}) / (n + 1).  (B11)

    cal_scores: điểm bất thường của n flow Benign trong tập "cal" (càng cao càng bất thường).
    Dùng np.searchsorted để tính nhanh O((n + m) log n) cho hàng triệu flow.
    """
    cal = np.asarray(cal_scores, dtype=float)
    test = np.asarray(test_scores, dtype=float)
    if cal.ndim != 1 or cal.size == 0:
        raise ValueError(f"cal_scores phải là mảng 1 chiều khác rỗng, nhận được dạng {cal.shape}")
    if test.ndim != 1:
        raise ValueError(f"test_scores phải là mảng 1 chiều, nhận được dạng {test.shape}")
    if np.isnan(cal).any() or np.isnan(test).any():
        raise ValueError("cal_scores và test_scores không được chứa NaN")

    cal_sorted = np.sort(cal)
    n = len(cal_sorted)
    n_ge = n - np.searchsorted(cal_sorted, test, side="left")
    return (1.0 + n_ge) / (n + 1.0)


def alert(pvalues: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Mảng bool: True nếu p ≤ alpha (bị coi là bất thường).  (B11)"""
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha phải trong (0, 1], nhận được {alpha}")
    return np.asarray(pvalues, dtype=float) <= alpha
