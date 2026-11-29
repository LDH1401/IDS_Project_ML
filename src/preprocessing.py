"""Tiền xử lý dùng chung cho bộ phân loại và bộ phát hiện bất thường.  Phụ trách: A (A5)

Mọi bước nằm trong sklearn Pipeline để chỉ fit trên tập train (tránh rò rỉ dữ liệu).
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from src import config

# Cột không bao giờ đưa vào mô hình
NON_FEATURE_COLS = (config.ID_COL, config.ATTACK_COL, "Label", config.LABEL_BIN, config.LABEL_FAMILY)


def feature_columns(df: pd.DataFrame, exclude_groups: tuple[str, ...] = ()) -> list[str]:
    """Danh sách cột đưa vào mô hình.  (A5, A10)

    Bỏ: NON_FEATURE_COLS, các cột trong features.yaml → drop, và các nhóm trong
    features.yaml → shortcut_candidates có tên trong exclude_groups, ví dụ ("ttl", "port"),
    dùng cho thí nghiệm loại bỏ shortcut (A10).
    """
    raise NotImplementedError("A5: feature_columns")


def build_preprocessor(kind: str = "tree", select_k: int | None = None,
                       pca_components: int | None = None) -> Pipeline:
    """Trả về Pipeline tiền xử lý CHƯA fit.  (A5)

    kind="tree":     cho Decision Tree, Random Forest, XGBoost (không cần chuẩn hoá)
    kind="distance": cho LR, SVM, KNN, Naive Bayes và bộ phát hiện bất thường
                     (log1p và StandardScaler là bắt buộc)

    Các bước gợi ý: log1p cho cột đếm/byte/thời gian; one-hot PROTOCOL; L7_PROTO lấy phần nguyên
    và gom giá trị hiếm; (tuỳ chọn) chọn select_k đặc trưng bằng mutual information;
    (tuỳ chọn) PCA với pca_components thành phần.
    """
    raise NotImplementedError("A5: build_preprocessor")
