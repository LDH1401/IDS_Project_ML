"""Giải thích mô hình và phân tích lỗi: SHAP, loại bỏ shortcut, case study.  Phụ trách: A (A9–A11)

shap được import bên trong hàm để module nhẹ khi chưa cần.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shap_values(model, X: pd.DataFrame, max_samples: int = 50_000):
    """Giá trị SHAP cho mô hình cây (TreeExplainer).  (A9)

    Lưu ý: nếu model là Pipeline, cần biến đổi X qua bước tiền xử lý trước và lấy tên đặc trưng
    sau tiền xử lý. Với mô hình không phải cây (SVM, KNN) dùng KernelExplainer, chỉ ≤ 500 mẫu.
    """
    raise NotImplementedError("A9: shap_values")


def shortcut_ablation(train: pd.DataFrame, tests: dict[str, pd.DataFrame], groups=("ttl", "port", "l7"),
                      model_name: str = "xgb") -> pd.DataFrame:
    """Train lại sau khi bỏ từng nhóm trong features.yaml → shortcut_candidates.  (A10)

    tests: {"S1": df_test_s1, "S4": df_test_s4}. Trả về bảng: nhóm bị bỏ × kịch bản → macro-F1.
    Nếu bỏ một nhóm làm S1 giảm ít nhưng S4 tăng → mô hình trước đó dựa vào lối tắt.
    """
    raise NotImplementedError("A10: shortcut_ablation")


def worst_misses(y_true, y_pred, score, benign_label="benign", k: int = 20) -> np.ndarray:
    """Vị trí của k flow tấn công bị bỏ sót mà mô hình tự tin nhất (score thấp nhất).  (A11)"""
    raise NotImplementedError("A11: worst_misses")
