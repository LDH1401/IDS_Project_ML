"""Phân tích dịch chuyển phân phối giữa hai mạng (UNSW và CIC-2018).  Phụ trách: B (B10)

Dùng để giải thích vì sao mô hình sụp ở kịch bản S4.
"""
from __future__ import annotations

import pandas as pd

from src import config


def adversarial_validation(X_a: pd.DataFrame, X_b: pd.DataFrame,
                           seed: int = config.RANDOM_STATE) -> tuple[float, pd.Series]:
    """Train một bộ phân loại để phân biệt flow của bộ A với flow của bộ B (nên chỉ dùng Benign).  (B10)

    Trả về (AUC qua cross-validation, độ quan trọng của đặc trưng sắp giảm dần).
    AUC gần 1 → hai mạng khác biệt lớn; các đặc trưng quan trọng nhất là đặc trưng gây dịch chuyển.
    """
    raise NotImplementedError("B10: adversarial_validation")


def ks_table(X_a: pd.DataFrame, X_b: pd.DataFrame) -> pd.DataFrame:
    """Kiểm định Kolmogorov–Smirnov cho từng cột chung: cột, statistic, p-value, sắp giảm theo statistic.  (B10)"""
    raise NotImplementedError("B10: ks_table")
