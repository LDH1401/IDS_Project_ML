"""Đọc CSV gốc, làm sạch, ánh xạ nhãn, lưu Parquet.  Phụ trách: A (A2, A4); B bổ sung subsample (B1)

Schema của data/processed/{bộ}.parquet (chốt ở C1, xem data/README.md):
    row_id        số thứ tự dòng 0..n-1; file chia và file dự đoán tham chiếu theo cột này
    <đặc trưng>   cột NetFlow, trừ các cột trong configs/features.yaml → drop
    Attack        tên tấn công gốc
    label_bin     0 = Benign, 1 = tấn công
    label_family  họ tấn công chung (configs/label_mapping.yaml)

Đã viết sẵn: processed_path, save_processed, load_processed.
Nhóm tự cài đặt: các hàm còn báo NotImplementedError.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src import config


# ------------------------------------------------------------------ nhóm tự cài đặt
def scan_raw(dataset: str) -> pl.LazyFrame:
    """Đọc LƯỜI file CSV gốc, không nạp hết vào RAM.  (A2, B1)

    Gợi ý: pl.scan_csv(config.raw_path(dataset)); ép các cột số về Float32/Int32 để tiết kiệm RAM.
    """
    raise NotImplementedError("A2/B1: scan_raw")


def subsample_stratified(lf: pl.LazyFrame, n_total: int, by: str = config.ATTACK_COL,
                         seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Lấy mẫu phân tầng khoảng n_total dòng, GIỮ TOÀN BỘ các lớp hiếm.  (B1)

    Gợi ý: đếm số dòng mỗi lớp trên LazyFrame; lớp nhỏ giữ hết; phần ngân sách còn lại chia cho
    các lớp lớn theo tỉ lệ. Chỉ gọi .collect() sau khi đã lọc, rồi .to_pandas().
    """
    raise NotImplementedError("B1: subsample_stratified")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Làm sạch dữ liệu.  (A2)

    - Bỏ các cột trong configs/features.yaml → drop (IP, cổng nguồn).
    - Thay ±inf bằng NaN rồi xử lý NaN (ghi rõ cách xử lý trong báo cáo).
    - KHÔNG khử trùng lặp ở đây: S1 cần dữ liệu còn trùng; S2 khử trùng lặp trong splits.make_s2().

    Trả về (df đã làm sạch, stats). stats có các khoá: n_rows, n_inf, n_nan, duplicate_ratio.
    """
    raise NotImplementedError("A2: clean")


def duplicate_ratio(df: pd.DataFrame, subset: list[str] | None = None) -> float:
    """Tỉ lệ dòng là bản sao của một dòng đứng trước, tính trên đặc trưng và nhãn (bỏ row_id).  (A2, B6)"""
    raise NotImplementedError("A2: duplicate_ratio")


def map_labels(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Thêm cột label_bin và label_family theo configs/label_mapping.yaml.  (A4)

    - So khớp tên tấn công không phân biệt hoa thường, bỏ khoảng trắng ở hai đầu.
    - Báo ValueError, liệt kê đủ các nhãn lạ, nếu cột Attack có giá trị chưa có trong file ánh xạ.
    """
    raise NotImplementedError("A4: map_labels")


# ------------------------------------------------------------------ đã viết sẵn
def processed_path(dataset: str) -> Path:
    config.check_dataset(dataset)
    return config.PROCESSED_DIR / f"{dataset}.parquet"


def save_processed(df: pd.DataFrame, dataset: str) -> Path:
    """Lưu data/processed/{bộ}.parquet; tự thêm cột row_id (0..n-1) nếu chưa có."""
    if config.ID_COL not in df.columns:
        df = df.reset_index(drop=True)
        df.insert(0, config.ID_COL, np.arange(len(df)))
    if not df[config.ID_COL].is_unique:
        raise ValueError(f"Cột {config.ID_COL} có giá trị trùng")
    path = processed_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_processed(dataset: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Đọc data/processed/{bộ}.parquet. Nếu chỉ đọc một số cột, luôn kèm cột row_id."""
    if columns is not None and config.ID_COL not in columns:
        columns = [config.ID_COL, *columns]
    return pd.read_parquet(processed_path(dataset), columns=columns)
