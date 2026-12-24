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
    S4        train trên bộ này, test trên bộ kia (S4 trên ba mạng: src/cross.py)

Khử trùng lặp (S2, S3, S4): hai flow là bản trùng nếu giống hệt nhau ở mọi đặc trưng mô hình nhìn thấy và ở
label_family (xem dedup_columns). Mỗi nhóm bản trùng giữ dòng đầu tiên, các dòng sau là "drop".

Ngẫu nhiên: mỗi lớp được chia bằng một luồng ngẫu nhiên riêng (theo seed và tên lớp), nên Benign ở S2 và ở
mọi S3-<họ> được chia giống hệt nhau, kể cả tập "cal". FPR của các kịch bản này đo trên cùng một tập Benign.

Đã viết sẵn: split_path, save_split, load_split, available_scenarios, load_scenario.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data
from src.preprocessing import NON_FEATURE_COLS


# ------------------------------------------------------------------ cài đặt (B4)
def make_s1(df: pd.DataFrame, test_size: float = 0.3, seed: int = config.RANDOM_STATE) -> pd.Series:
    """S1: chia ngẫu nhiên, stratified theo label_family, trên dữ liệu CÒN trùng lặp.  (B4)"""
    return _series(_stratified(df[config.LABEL_FAMILY].to_numpy(), test_size, seed), df)


def make_s2(df: pd.DataFrame, test_size: float = 0.3, seed: int = config.RANDOM_STATE) -> pd.Series:
    """S2: khử trùng lặp (các bản sao đánh dấu "drop") rồi chia ngẫu nhiên stratified.  (B4)

    Yêu cầu: không có dòng nào ở "test" giống hệt (đặc trưng và nhãn) một dòng ở "train".
    """
    keep = ~duplicated(df)
    out = np.full(len(df), "drop", dtype=object)
    out[keep] = _stratified(df[config.LABEL_FAMILY].to_numpy()[keep], test_size, seed)
    return _series(out, df)


def make_s3(df: pd.DataFrame, held_out_family: str, test_size: float = 0.3,
            seed: int = config.RANDOM_STATE) -> pd.Series:
    """S3 (leave-one-attack-out), làm trên dữ liệu đã khử trùng lặp như S2.  (B4)

    - Toàn bộ flow thuộc held_out_family → "test". Họ này KHÔNG được xuất hiện trong "train" hay "cal".
    - Benign chia train/test như S2 (đúng cùng các dòng).
    - Các họ tấn công khác → "train". Theo kế hoạch mục 4.2, tập test chỉ gồm họ bị giấu và Benign, nên
      Detection Rate ở S3 chính là tỉ lệ bắt được tấn công zero-day.
    """
    family = df[config.LABEL_FAMILY].to_numpy()
    held = family == held_out_family
    if held_out_family == config.BENIGN or not held.any():
        raise ValueError(f"held_out_family phải là một họ tấn công có trong dữ liệu, nhận được {held_out_family!r}")
    keep = ~duplicated(df)
    benign = family == config.BENIGN
    out = np.full(len(df), "drop", dtype=object)
    out[keep & ~benign] = "train"
    out[keep & held] = "test"
    out[keep & benign] = _stratified(family[keep & benign], test_size, seed)
    return _series(out, df)


def make_s4(df: pd.DataFrame) -> pd.Series:
    """S4, cho bộ dùng để train: khử trùng lặp ("drop"), mọi dòng còn lại là "train".  (B4)

    Không cần "test": tập test của S4 là toàn bộ bộ còn lại (xem load_scenario).
    """
    return _series(np.where(duplicated(df), "drop", "train").astype(object), df)


def add_calibration(split: pd.Series, df: pd.DataFrame, cal_frac: float = 0.2,
                    seed: int = config.RANDOM_STATE) -> pd.Series:
    """Chuyển cal_frac số flow Benign đang là "train" sang "cal".  (B4, B11)

    Trả về Series mới, không sửa split truyền vào. Số dòng chuyển là round(cal_frac · số Benign ở "train").
    """
    if not split.index.equals(df.index):
        raise ValueError("split phải có cùng index với df")
    _check_fraction(cal_frac, "cal_frac")
    out = split.to_numpy(dtype=object, copy=True)
    pool = np.flatnonzero((out == "train") & (df[config.LABEL_FAMILY].to_numpy() == config.BENIGN))
    n_cal = round(cal_frac * len(pool))
    out[pool[_rng(seed, "cal").permutation(len(pool))[:n_cal]]] = "cal"
    return _series(out, df)


def holdout(df: pd.DataFrame, test_size: float = 0.3, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Mảng bool: các dòng giữ lại để test trong cùng một mạng. df: flow ĐÃ khử trùng lặp.  (C8)

    Chia như S2: với các dòng khác "drop" của file S4, kết quả đúng là tập test của S2, không cần file chia S2.
    """
    return _stratified(df[config.LABEL_FAMILY].to_numpy(), test_size, seed) == "test"


def dedup_columns(df: pd.DataFrame) -> list[str]:
    """Các cột dùng để nhận diện bản trùng lặp: mọi đặc trưng mô hình nhìn thấy, cộng label_family.  (B4)

    Bỏ row_id, các cột nhãn khác và các cột định danh trong features.yaml → drop (IP, cổng nguồn, mã truy vấn DNS) trước khi
    so sánh, theo kế hoạch mục 4.2: "khử trùng lặp, bỏ cột định danh trước khi chia". Hai flow chỉ khác nhau
    ở IP hay cổng nguồn là bản trùng, vì mô hình thấy chúng giống hệt nhau. So theo label_family chứ không
    theo Attack, vì bộ phân loại học label_family: hai flow giống hệt nhau, cùng họ, khác tên tấn công gốc
    (ví dụ DoS-Hulk và DDoS-HOIC) cũng là rò rỉ nếu một dòng ở train, một dòng ở test.
    """
    skip = {*NON_FEATURE_COLS, *config.load_yaml("features")["drop"]}
    return [c for c in df.columns if c not in skip] + [config.LABEL_FAMILY]


def duplicated(df: pd.DataFrame) -> np.ndarray:
    """Mảng bool: True nếu dòng là bản sao của một dòng đứng trước nó (theo dedup_columns).  (B4)"""
    return df.duplicated(subset=dedup_columns(df), keep="first").to_numpy()


def _stratified(labels: np.ndarray, test_size: float, seed: int) -> np.ndarray:
    """"train"/"test" cho từng dòng: trong mỗi lớp có n dòng, round(test_size · n) dòng ngẫu nhiên vào "test"."""
    _check_fraction(test_size, "test_size")
    out = np.full(len(labels), "train", dtype=object)
    codes, classes = pd.factorize(labels, sort=True)
    for k, name in enumerate(classes):
        pos = np.flatnonzero(codes == k)
        n_test = round(test_size * len(pos))
        out[pos[_rng(seed, "test", str(name)).permutation(len(pos))[:n_test]]] = "test"
    return out


def _rng(seed: int, *key: str) -> np.random.Generator:
    """Luồng ngẫu nhiên riêng cho mỗi khoá, giống nhau giữa các lần chạy.

    Dùng crc32 thay cho hash() vì hash() của chuỗi đổi giá trị mỗi lần khởi động Python.
    """
    return np.random.default_rng([seed, zlib.crc32("/".join(key).encode())])


def _check_fraction(value: float, name: str) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} phải trong khoảng (0, 1), nhận được {value}")


def _series(values: np.ndarray, df: pd.DataFrame) -> pd.Series:
    return pd.Series(values, index=df.index, name="split")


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
