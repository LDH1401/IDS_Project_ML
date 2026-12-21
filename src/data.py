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

# Lấy mẫu (B1): lớp có không quá MIN_PER_CLASS dòng được giữ hết; lớp lớn hơn được ít nhất chừng ấy dòng.
MIN_PER_CLASS = 10_000
_ROW_IDX = "__row_idx"            # cột tạm: số thứ tự dòng trong file gốc


# ------------------------------------------------------------------ nhóm tự cài đặt
def scan_raw(dataset: str) -> pl.LazyFrame:
    """Đọc LƯỜI file CSV gốc, không nạp hết vào RAM.  (A2, B1)

    - Cột IP và Attack đọc dạng chuỗi; mọi cột còn lại đọc dạng Float64.
      Không dùng Int32/Float32: nhiều trường NetFlow là số nguyên không dấu 32 bit (tới 4.294.967.295,
      vượt Int32), còn Float32 làm sai các số nguyên lớn, khiến việc đếm bản trùng lặp sai theo.
      Khi lấy mẫu (subsample_stratified) chỉ phần được chọn mới nạp vào RAM. Từ C6 CIC-2018 giữ toàn bộ:
      scripts/01_prepare_data.py nạp cả file, cần máy nhiều RAM (Colab High-RAM, xem README).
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
                         seed: int = config.RANDOM_STATE,
                         min_per_class: int = MIN_PER_CLASS) -> pd.DataFrame:
    """Lấy mẫu phân tầng đúng n_total dòng theo cột `by`, GIỮ TOÀN BỘ các lớp hiếm.  (B1)

    Số dòng giữ lại của mỗi lớp (xem _quotas):
    - lớp có không quá min_per_class dòng: giữ hết;
    - lớp lớn hơn: max(min_per_class, λ × số dòng của lớp), cùng một λ cho mọi lớp, chọn λ để tổng
      đúng bằng n_total. Các lớp lớn giữ nguyên tỉ lệ với nhau; lớp vừa không bị lấy mẫu đến mức
      còn quá ít dòng.
    Đọc file hai lượt, không lần nào nạp cả file vào RAM:
    1. chỉ đọc cột `by`, đếm từng lớp rồi bốc ngẫu nhiên số thứ tự các dòng cần giữ (numpy, seed cố định);
    2. đọc lại cả file và chỉ giữ các dòng đã bốc, thứ tự dòng như trong file gốc.
    Nếu n_total không nhỏ hơn số dòng của file thì giữ toàn bộ.
    Số dòng mỗi lớp trước và sau khi lấy mẫu nằm ở df.attrs["subsample"]: {lớp: (số dòng gốc, số dòng giữ)}.
    """
    if n_total <= 0:
        raise ValueError(f"n_total phải dương, nhận được {n_total}")
    groups = (
        lf.select(by).with_row_index(_ROW_IDX)
        .group_by(by).agg(pl.col(_ROW_IDX))
        .collect(engine="streaming")
    )
    names = groups[by].to_list()
    rows = dict(zip(names, groups[_ROW_IDX]))
    counts = {k: len(v) for k, v in rows.items()}
    quotas = _quotas(counts, n_total, min_per_class)

    rng = np.random.default_rng(seed)
    keep = []
    for name in sorted(rows, key=_class_order):                   # thứ tự cố định để kết quả lặp lại được
        idx, q = rows[name].to_numpy(), quotas[name]
        keep.append(idx if q >= len(idx) else rng.choice(idx, size=q, replace=False))
    keep = np.sort(np.concatenate(keep))

    out = (
        lf.with_row_index(_ROW_IDX)
        .filter(pl.col(_ROW_IDX).is_in(pl.Series(keep).implode()))
        .drop(_ROW_IDX)
        .collect(engine="streaming")
    )
    got = dict(out.group_by(by).len().iter_rows())
    if got != {k: q for k, q in quotas.items() if q}:
        raise RuntimeError("Số dòng lấy được không khớp kế hoạch lấy mẫu: thứ tự dòng giữa hai lượt đọc bị lệch")
    df = out.to_pandas()
    df.attrs["subsample"] = {
        "<trống>" if k is None else str(k): (counts[k], quotas[k]) for k in sorted(counts, key=_class_order)
    }
    return df


def sample_stratified(df: pd.DataFrame, n_total: int, by: str = config.LABEL_FAMILY,
                      seed: int = config.RANDOM_STATE, min_per_class: int = MIN_PER_CLASS) -> pd.DataFrame:
    """Lấy mẫu phân tầng đúng n_total dòng của một DataFrame đã nạp vào RAM.  (A6)

    Cùng quy tắc chia số dòng với subsample_stratified (_quotas): lớp có không quá min_per_class dòng giữ
    hết, lớp lớn hơn được ít nhất min_per_class dòng, phần còn lại chia theo tỉ lệ. Dùng để lấy tập train
    con cho SVM, KNN (scripts/03_run_classifiers.py). Giữ nguyên index và thứ tự dòng; nếu n_total không
    nhỏ hơn số dòng thì trả về toàn bộ.
    """
    if n_total <= 0:
        raise ValueError(f"n_total phải dương, nhận được {n_total}")
    if df[by].isna().any():
        raise ValueError(f"Cột {by!r} có giá trị trống")
    labels = df[by].to_numpy()
    counts = df[by].value_counts().to_dict()
    quotas = _quotas(counts, n_total, min_per_class)
    rng = np.random.default_rng(seed)
    keep = []
    for name in sorted(counts, key=_class_order):                 # thứ tự cố định để kết quả lặp lại được
        idx, q = np.flatnonzero(labels == name), quotas[name]
        keep.append(idx if q >= len(idx) else rng.choice(idx, size=q, replace=False))
    return df.iloc[np.sort(np.concatenate(keep))]


def _class_order(name) -> tuple:
    return (name is None, str(name))


def _quotas(counts: dict, n_total: int, min_per_class: int) -> dict:
    """Chia ngân sách n_total dòng cho các lớp (dùng trong subsample_stratified). Tính bằng số nguyên nên
    tổng luôn đúng bằng n_total; phần lẻ cấp cho các lớp có phần dư lớn nhất.
    Nếu riêng mức sàn min_per_class đã vượt ngân sách: mọi lớp bị chặn ở cùng một trần (lớp nhỏ hơn trần vẫn giữ hết).
    """
    if n_total >= sum(counts.values()):
        return dict(counts)
    if sum(min(c, min_per_class) for c in counts.values()) >= n_total:
        return _cap_quotas(counts, n_total)

    quota = {k: c for k, c in counts.items() if c <= min_per_class}         # lớp hiếm: giữ hết
    big = {k: c for k, c in counts.items() if c > min_per_class}
    budget = n_total - sum(quota.values())
    while True:                                   # lớp nào chia theo tỉ lệ được ít hơn mức sàn thì nhận mức sàn
        total = sum(big.values())
        small = [k for k, c in big.items() if budget * c < min_per_class * total]
        if not small:
            break
        for k in small:
            quota[k] = min_per_class
            budget -= min_per_class
            del big[k]
    share = {k: divmod(budget * c, total) for k, c in big.items()}           # λ = budget / total
    leftover = budget - sum(q for q, _ in share.values())
    by_remainder = sorted(share, key=lambda k: (-share[k][1], _class_order(k)))
    for k in big:
        quota[k] = share[k][0] + (k in by_remainder[:leftover])
    return quota


def _cap_quotas(counts: dict, n_total: int) -> dict:
    """Mọi lớp lấy min(số dòng, T), chọn trần T để tổng đúng bằng n_total."""
    quota, budget = {}, n_total
    items = sorted(counts.items(), key=lambda kv: (kv[1], _class_order(kv[0])))
    for i, (k, c) in enumerate(items):
        left = len(items) - i
        if c * left <= budget:
            quota[k], budget = c, budget - c
            continue
        cap, extra = divmod(budget, left)                 # các lớp còn lại đều lớn hơn trần
        for j, (k2, _) in enumerate(items[i:]):
            quota[k2] = cap + (j < extra)
        break
    return quota


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Làm sạch dữ liệu.  (A2)

    Các bước (ghi vào báo cáo, mục làm sạch dữ liệu):
    1. Bỏ các cột trong configs/features.yaml → drop: IP nguồn, IP đích (định danh máy, gây rò rỉ),
       cổng nguồn và mã truy vấn DNS (giá trị ngẫu nhiên của từng kết nối, từng truy vấn).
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
        duplicate_ratio           tỉ lệ bản trùng lặp, tính sau khi đã bỏ các cột trong drop
    """
    drop_cols = config.load_yaml("features")["drop"]
    n_raw = len(df)
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    label_cols = [c for c in (RAW_LABEL_COL, config.ATTACK_COL) if c in df.columns]
    has_label = df[label_cols].notna().all(axis=1)
    if not has_label.all():             # đủ nhãn thì không lọc: lọc chép lại cả bảng (~7 GB với CIC-2018 đầy đủ)
        df = df.loc[has_label]
    df = df.reset_index(drop=True)

    # Từng cột một thay vì cả khối cột số: cùng kết quả, nhưng không tạo thêm vài bản sao của cả bảng (C6).
    not_features = {config.ID_COL, RAW_LABEL_COL, config.ATTACK_COL, config.LABEL_BIN, config.LABEL_FAMILY}
    num_cols = [c for c in df.select_dtypes("number").columns if c not in not_features]
    inf_by_col, nan_by_col = {}, {}
    for c in num_cols:
        col = df[c]
        inf_by_col[c] = int(np.isinf(col).sum())
        nan_by_col[c] = int(col.isna().sum())
        if inf_by_col[c] or nan_by_col[c]:
            df[c] = col.replace([np.inf, -np.inf], np.nan).fillna(0)
    if RAW_LABEL_COL in df.columns and pd.api.types.is_numeric_dtype(df[RAW_LABEL_COL]):
        df[RAW_LABEL_COL] = df[RAW_LABEL_COL].astype("int8")

    stats = {
        "n_rows_raw": n_raw,
        "n_rows": len(df),
        "n_dropped_no_label": n_raw - len(df),
        "n_inf": sum(inf_by_col.values()),
        "n_nan": sum(nan_by_col.values()),
        "inf_by_col": {c: v for c, v in inf_by_col.items() if v},
        "nan_by_col": {c: v for c, v in nan_by_col.items() if v},
        "duplicate_ratio": duplicate_ratio(df),
    }
    return df, stats


def duplicate_ratio(df: pd.DataFrame | pl.LazyFrame, subset: list[str] | None = None) -> float:
    """Tỉ lệ dòng là bản sao của một dòng đứng trước, tính trên đặc trưng và nhãn (bỏ row_id).  (A2, B1, B6)

    subset: các cột dùng để so sánh; mặc định là mọi cột trừ row_id.
    Ví dụ: 3 dòng giống hệt nhau thì 2 dòng sau được tính là bản sao.
    Nhận cả pl.LazyFrame (B1): khi đó đọc theo luồng và so sánh mã băm 64 bit của từng dòng, nên dùng được
    cho file CSV gốc quá lớn so với RAM. Xác suất hai dòng khác nhau trùng mã băm là không đáng kể.
    """
    if isinstance(df, pl.LazyFrame):
        names = df.collect_schema().names()
        cols = list(subset) if subset is not None else [c for c in names if c != config.ID_COL]
        n, n_unique = (
            df.select(n=pl.len(), n_unique=pl.struct(cols).hash(seed=0).n_unique())
            .collect(engine="streaming").row(0)
        )
        return 1 - n_unique / n if n else 0.0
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
