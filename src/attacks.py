"""Tấn công đối kháng có ràng buộc và phòng vệ.  Phụ trách: A (A12, A13); B dùng cho mức 2 (B12)

Threat model (kế hoạch mục 4.4): kẻ tấn công hộp đen, chỉ sửa traffic của chính mình, chỉ được TĂNG
các cột trong features.yaml → attacker_controllable, không được sửa cột protected.

Ba mức đánh giá:
    mức 1 (A12)  tấn công bộ phân loại, đo Recall theo ε
    mức 2 (B12)  cho các flow đã né bộ phân loại đi qua bộ phát hiện bất thường
    mức 3 (C3)   tấn công thích ứng nhắm cả hệ lai (tuỳ chọn)

Đã viết sẵn: load_constraints. Nhóm tự cài đặt: các hàm còn lại.
Luôn nhiễu trên giá trị THÔ (trước log1p, chuẩn hoá) rồi cho đi qua toàn bộ Pipeline.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src import config


def load_constraints() -> dict:
    """Đọc ràng buộc từ configs/features.yaml: attacker_controllable, derived, protected."""
    cfg = config.load_yaml("features")
    return {key: cfg[key] for key in ("attacker_controllable", "derived", "protected")}


def project(x_adv: pd.DataFrame, x0: pd.DataFrame, eps: float, constraints: dict | None = None) -> pd.DataFrame:
    """Đưa các flow đã sửa về miền hợp lệ.  (A12)

    - cột "increase":     x0 ≤ x ≤ x0 · (1 + eps)
    - cột "increase_int": như trên, rồi làm tròn xuống số nguyên (vẫn ≥ x0)
    - cột protected:      giữ nguyên giá trị của x0
    - cột derived:        tính lại từ các cột gốc
    Lưu ý cột có giá trị 0: (1 + eps) · 0 = 0 nên không tăng được. Nếu cho phép cộng thêm
    một lượng tuyệt đối nhỏ, ghi rõ trong threat model.
    """
    raise NotImplementedError("A12: project")


def random_attack(predict_proba: Callable, x0: pd.DataFrame, eps: float, n_tries: int = 50,
                  seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, np.ndarray]:
    """Baseline: thử nhiễu ngẫu nhiên trong miền ràng buộc. Trả về (x_adv, mảng bool né thành công).  (A12)"""
    raise NotImplementedError("A12: random_attack")


def greedy_attack(predict_proba: Callable, x0: pd.DataFrame, eps: float, step: float = 0.1,
                  max_iter: int = 30, threshold: float = 0.5) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Tấn công tham lam: mỗi vòng tăng đặc trưng làm giảm P(tấn công) nhiều nhất.  (A12)

    predict_proba(X) trả về xác suất "là tấn công" của toàn bộ Pipeline trên giá trị thô.
    Trả về (x_adv, mảng bool né thành công, số truy vấn mỗi flow).
    """
    raise NotImplementedError("A12: greedy_attack")


def adversarial_training(make_model: Callable, X_train: pd.DataFrame, y_train, attack: Callable,
                         rounds: int = 3):
    """Lặp: train → tấn công các flow tấn công của TẬP TRAIN → thêm mẫu đã né (giữ nhãn) → train lại.  (A13)

    So sánh với tăng cường bằng nhiễu ngẫu nhiên cùng số mẫu, để chứng minh khác biệt nằm ở cách chọn mẫu.
    """
    raise NotImplementedError("A13: adversarial_training")
