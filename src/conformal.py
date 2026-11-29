"""Conformal anomaly detection: đặt ngưỡng cho bộ phát hiện bất thường có bảo đảm FPR ≤ α.  Phụ trách: B (B11)

Ý tưởng (kế hoạch mục 4.5): nếu traffic bình thường mới có cùng phân phối với tập hiệu chuẩn,
tỉ lệ báo động giả không vượt quá α. Cần kiểm chứng ở S1/S2 và chỉ ra đảm bảo này bị phá ở S4.
"""
from __future__ import annotations

import numpy as np


def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """p(x) = (1 + #{s_i ≥ s(x)}) / (n + 1).  (B11)

    cal_scores: điểm bất thường của n flow Benign trong tập "cal" (càng cao càng bất thường).
    Gợi ý: sắp xếp cal_scores rồi dùng np.searchsorted để tính nhanh cho hàng triệu flow.
    """
    raise NotImplementedError("B11: conformal_pvalues")


def alert(pvalues: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Mảng bool: True nếu p ≤ alpha (bị coi là bất thường).  (B11)"""
    raise NotImplementedError("B11: alert")
