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

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src import config

# CSV NetFlow v2: 43 đặc trưng + Label + Attack. Chỉ hai cột IP và Attack là chuỗi, còn lại là số.
N_COLS_V2 = 45
STRING_COLS = ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", config.ATTACK_COL)
RAW_LABEL_COL = "Label"


# ------------------------------------------------------------------ nhóm tự cài đặt
def scan_raw(dataset: str) -> pl.LazyFrame:
    """Đọc LƯỜI file CSV gốc, không nạp hết vào RAM.  (A2, B1)

    - Cột IP và Attack đọc dạng chuỗi; mọi cột còn lại đọc dạng Float64.
      Không dùng Int32/Float32: nhiều trường NetFlow là số nguyên không dấu 32 bit (tới 4.294.967.295,
      vượt Int32), còn Float32 làm sai các số nguyên lớn, khiến việc đếm bản trùng lặp sai theo.
      RAM không đáng lo vì chỉ collect() sau khi đã lấy mẫu.
    - Kiểm tra đúng bản NetFlow v2: báo lỗi nếu thiếu cột Label hoặc Attack; cảnh báo nếu số cột khác 45.
    """
    path = config.raw_path(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Tải file CSV gốc vào {config.RAW_DIR} (xem data/README.md)."
        )
    header = pl.read_csv(path, n_rows=0).columns
    missing = {RAW_LABEL_COL, config.ATTACK_COL} - set(header)
    if missing:
        raise ValueError(
            f"{path.name} thiếu cột {sorted(missing)}: không phải bản NetFlow v2 (xem data/README.md)"
        )
    if len(header) != N_COLS_V2:
        warnings.warn(
            f"{path.name} có {len(header)} cột, bản NetFlow v2 có {N_COLS_V2} cột: kiểm tra lại file",
            stacklevel=2,
        )
    schema = {c: pl.String if c in STRING_COLS else pl.Float64 for c in header}
    return pl.scan_csv(path, schema=schema)


def subsample_stratified(lf: pl.LazyFrame, n_total: int, by: str = config.ATTACK_COL,
                         seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Lấy mẫu phân tầng khoảng n_total dòng, GIỮ TOÀN BỘ các lớp hiếm.  (B1)

    Gợi ý: đếm số dòng mỗi lớp trên LazyFrame; lớp nhỏ giữ hết; phần ngân sách còn lại chia cho
    các lớp lớn theo tỉ lệ. Chỉ gọi .collect() sau khi đã lọc, rồi .to_pandas().
    """
    raise NotImplementedError("B1: subsample_stratified")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Làm sạch dữ liệu.  (A2)

    Các bước (ghi vào báo cáo, mục làm sạch dữ liệu):
    1. Bỏ các cột trong configs/features.yaml → drop: IP nguồn, IP đích (định danh máy, gây rò rỉ)
       và cổng nguồn (gần như ngẫu nhiên).
    2. Bỏ các dòng thiếu nhãn (Label hoặc Attack rỗng): không dùng được để train hay đánh giá.
    3. Ở các cột đặc trưng số: đổi ±inf thành NaN, rồi điền 0 cho mọi NaN. Không bỏ dòng, để tỉ lệ
       các lớp không bị lệch nếu các giá trị lỗi tập trung ở một loại tấn công (±inf thường sinh ra khi
       tính tốc độ byte/giây với thời lượng bằng 0; thông tin đó vẫn còn ở các cột thời lượng).
       Không điền bằng trung bình hay trung vị: các thống kê đó tính trên toàn bộ dữ liệu, trước khi
       chia train/test, nên gây rò rỉ.
    4. KHÔNG khử trùng lặp ở đây: S1 cần dữ liệu còn trùng; S2 khử trùng lặp trong splits.make_s2().

    Trả về (df đã làm sạch, stats). stats gồm:
        n_rows_raw, n_rows        số dòng trước và sau khi làm sạch
        n_dropped_no_label        số dòng bị bỏ vì thiếu nhãn
        n_inf, n_nan              số giá trị ±inf và NaN ban đầu ở các cột đặc trưng (NaN không tính inf)
        inf_by_col, nan_by_col    chi tiết theo cột, chỉ liệt kê cột có giá trị lỗi
        duplicate_ratio           tỉ lệ bản trùng lặp, tính sau khi đã bỏ cột IP và cổng nguồn
    """
    drop_cols = config.load_yaml("features")["drop"]
    n_raw = len(df)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    label_cols = [c for c in (RAW_LABEL_COL, config.ATTACK_COL) if c in df.columns]
    df = df.loc[df[label_cols].notna().all(axis=1)].reset_index(drop=True)

    not_features = {config.ID_COL, RAW_LABEL_COL, config.ATTACK_COL, config.LABEL_BIN, config.LABEL_FAMILY}
    num_cols = [c for c in df.select_dtypes("number").columns if c not in not_features]
    num = df[num_cols]
    inf_by_col = np.isinf(num).sum()
    nan_by_col = num.isna().sum()
    df[num_cols] = num.replace([np.inf, -np.inf], np.nan).fillna(0)
    if RAW_LABEL_COL in df.columns and pd.api.types.is_numeric_dtype(df[RAW_LABEL_COL]):
        df[RAW_LABEL_COL] = df[RAW_LABEL_COL].astype("int8")

    stats = {
        "n_rows_raw": n_raw,
        "n_rows": len(df),
        "n_dropped_no_label": n_raw - len(df),
        "n_inf": int(inf_by_col.sum()),
        "n_nan": int(nan_by_col.sum()),
        "inf_by_col": {c: int(v) for c, v in inf_by_col.items() if v},
        "nan_by_col": {c: int(v) for c, v in nan_by_col.items() if v},
        "duplicate_ratio": duplicate_ratio(df),
    }
    return df, stats


def duplicate_ratio(df: pd.DataFrame, subset: list[str] | None = None) -> float:
    """Tỉ lệ dòng là bản sao của một dòng đứng trước, tính trên đặc trưng và nhãn (bỏ row_id).  (A2, B6)

    subset: các cột dùng để so sánh; mặc định là mọi cột trừ row_id.
    Ví dụ: 3 dòng giống hệt nhau thì 2 dòng sau được tính là bản sao.
    """
    if len(df) == 0:
        return 0.0
    cols = list(subset) if subset is not None else [c for c in df.columns if c != config.ID_COL]
    return float(df.duplicated(subset=cols, keep="first").mean())


def map_labels(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Thêm cột label_bin và label_family theo configs/label_mapping.yaml.  (A4)

    - So khớp tên tấn công không phân biệt hoa thường, bỏ khoảng trắng ở hai đầu.
    - Báo ValueError, liệt kê đủ các nhãn lạ, nếu cột Attack có giá trị chưa có trong file ánh xạ.
    - Báo ValueError nếu file ánh xạ trỏ tới họ không có trong `families`, hoặc một tên bị ánh xạ tới hai họ.
    - Nếu có cột Label gốc: cảnh báo khi label_bin lệch với Label (nhãn gốc không nhất quán).
    Cột Attack giữ nguyên giá trị gốc; trả về bản sao có thêm label_bin (int8) và label_family.
    """
    config.check_dataset(dataset)
    cfg = config.load_yaml("label_mapping")
    families = set(cfg["families"])
    lookup: dict[str, str] = {}
    for name, fam in cfg[dataset].items():
        key = str(name).strip().lower()
        if fam not in families:
            raise ValueError(f"label_mapping.yaml ({dataset}): {name!r} trỏ tới họ {fam!r} không có trong families")
        if lookup.get(key, fam) != fam:
            raise ValueError(f"label_mapping.yaml ({dataset}): {name!r} bị ánh xạ tới hai họ khác nhau")
        lookup[key] = fam

    attack = df[config.ATTACK_COL]
    family = attack.astype("string").str.strip().str.lower().map(lookup)
    unknown = family.isna()
    if unknown.any():
        names = sorted({"<trống>" if pd.isna(v) else str(v) for v in attack[unknown].unique()})
        raise ValueError(
            f"{int(unknown.sum()):,} dòng có tên tấn công chưa có trong configs/label_mapping.yaml "
            f"({dataset}): {names}. Thêm các tên này vào file ánh xạ rồi chạy lại."
        )

    out = df.copy()
    out[config.LABEL_BIN] = (family != config.BENIGN).astype("int8").to_numpy()
    out[config.LABEL_FAMILY] = family.astype(str).to_numpy()
    if RAW_LABEL_COL in out.columns:
        raw = pd.to_numeric(out[RAW_LABEL_COL], errors="coerce")
        n_diff = int((raw.notna() & (raw != out[config.LABEL_BIN])).sum())
        if n_diff:
            warnings.warn(f"{n_diff:,} dòng có label_bin khác cột Label gốc: kiểm tra lại dữ liệu", stacklevel=2)
    return out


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
