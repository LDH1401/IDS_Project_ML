"""Tạo cách chia dữ liệu cho 4 kịch bản đánh giá.  Phụ trách: B (B4)

Một cách chia là một pd.Series cùng index với DataFrame, giá trị thuộc {"train", "cal", "test", "drop"}:
    train  dùng để train
    cal    flow Benign tách từ tập train, KHÔNG dùng để train, chỉ dùng cho conformal (B11)
    test   dùng để đánh giá
    drop   bị loại (ví dụ bản trùng lặp ở S2, S3, S4)
Lưu ra data/splits/{bộ}_{kịch bản}.parquet với hai cột row_id, split.

Kịch bản (chi tiết ở docs/Ke_hoach_De_tai_3_IDS.docx, mục 4.2):
    S1        chia ngẫu nhiên trên dữ liệu CÒN trùng lặp
    S2        khử trùng lặp, rồi chia ngẫu nhiên
    S3-<họ>   giấu hẳn một họ tấn công khỏi train (zero-day)
    S4        train trên bộ này, test trên bộ kia

Đã viết sẵn: split_path, save_split, load_split, available_scenarios, load_scenario.
Nhóm tự cài đặt: các hàm make_* và add_calibration.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config, data


# ------------------------------------------------------------------ nhóm tự cài đặt
def make_s1(df: pd.DataFrame, test_size: float = 0.3, seed: int = config.RANDOM_STATE) -> pd.Series:
    """S1: chia ngẫu nhiên, stratified theo label_family, trên dữ liệu CÒN trùng lặp.  (B4)"""
    raise NotImplementedError("B4: make_s1")


def make_s2(df: pd.DataFrame, test_size: float = 0.3, seed: int = config.RANDOM_STATE) -> pd.Series:
    """S2: khử trùng lặp (các bản sao đánh dấu "drop") rồi chia ngẫu nhiên stratified.  (B4)

    Yêu cầu: không có dòng nào ở "test" giống hệt (đặc trưng và nhãn) một dòng ở "train".
    """
    raise NotImplementedError("B4: make_s2")


def make_s3(df: pd.DataFrame, held_out_family: str, test_size: float = 0.3,
            seed: int = config.RANDOM_STATE) -> pd.Series:
    """S3 (leave-one-attack-out), làm trên dữ liệu đã khử trùng lặp như S2.  (B4)

    - Toàn bộ flow thuộc held_out_family → "test". Họ này KHÔNG được xuất hiện trong "train" hay "cal".
    - Benign chia train/test như S2.
    - Các họ tấn công khác → "train" (có thể giữ một phần ở "test" nếu muốn đo thêm).
    """
    raise NotImplementedError("B4: make_s3")


def make_s4(df: pd.DataFrame) -> pd.Series:
    """S4, cho bộ dùng để train: khử trùng lặp ("drop"), mọi dòng còn lại là "train".  (B4)

    Không cần "test": tập test của S4 là toàn bộ bộ còn lại (xem load_scenario).
    """
    raise NotImplementedError("B4: make_s4")


def add_calibration(split: pd.Series, df: pd.DataFrame, cal_frac: float = 0.2,
                    seed: int = config.RANDOM_STATE) -> pd.Series:
    """Chuyển cal_frac số flow Benign đang là "train" sang "cal".  (B4, B11)"""
    raise NotImplementedError("B4: add_calibration")


# ------------------------------------------------------------------ đã viết sẵn
def split_path(dataset: str, scenario: str) -> Path:
    config.check_dataset(dataset)
    config.check_name_part(scenario)
    return config.SPLITS_DIR / f"{dataset}_{scenario}.parquet"


def save_split(split: pd.Series, df: pd.DataFrame, dataset: str, scenario: str) -> Path:
    """Lưu cách chia (Series cùng index với df) ra data/splits/{bộ}_{kịch bản}.parquet."""
    split = split.reindex(df.index)
    bad = set(split.dropna().unique()) - set(config.SPLIT_VALUES)
    if split.isna().any() or bad:
        raise ValueError(f"split phải gán cho mọi dòng một giá trị trong {config.SPLIT_VALUES}; lạ: {bad}")
    out = pd.DataFrame({config.ID_COL: df[config.ID_COL].to_numpy(), "split": split.to_numpy()})
    path = split_path(dataset, scenario)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def load_split(dataset: str, scenario: str) -> pd.DataFrame:
    """Đọc file chia: DataFrame hai cột row_id, split."""
    return pd.read_parquet(split_path(dataset, scenario))


def available_scenarios(dataset: str) -> list[str]:
    """Các kịch bản đã có file chia cho một bộ, ví dụ ['S1', 'S2', 'S3-dos', 'S4']."""
    config.check_dataset(dataset)
    return sorted(p.stem.split("_", 1)[1] for p in config.SPLITS_DIR.glob(f"{dataset}_*.parquet"))


def load_scenario(dataset: str, scenario: str) -> dict[str, pd.DataFrame]:
    """Trả về {"train", "cal", "test"} của một kịch bản, theo đúng quy ước.

    - S1, S2, S3-<họ>: cả ba phần lấy từ cùng bộ `dataset`.
    - S4: train và cal lấy từ `dataset`; test là toàn bộ bộ còn lại, trừ các dòng "drop"
      trong file S4 của bộ đó.
    """
    df = data.load_processed(dataset).merge(load_split(dataset, scenario), on=config.ID_COL)
    parts = {name: df[df["split"] == name].drop(columns="split") for name in ("train", "cal", "test")}
    if scenario == "S4":
        other = config.other_dataset(dataset)
        df_other = data.load_processed(other).merge(load_split(other, "S4"), on=config.ID_COL)
        parts["test"] = df_other[df_other["split"] != "drop"].drop(columns="split")
    return parts
