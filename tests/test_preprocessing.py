"""Kiểm tra làm sạch, lấy mẫu, ánh xạ nhãn và tiền xử lý (A2, A4, A5, B1)."""
import numpy as np
import pandas as pd
import polars as pl
import pytest
from helpers import make_flows, needs_impl

from src import config, data, preprocessing

LEAKY = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]


def _raw_csv(tmp_path, monkeypatch, n=20, drop=()):
    """Ghi một file CSV giả dạng NetFlow v2 gốc (có Label, Attack) vào data/raw tạm thời."""
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    raw = make_flows(n, n_duplicates=0).drop(columns=[config.ID_COL, config.LABEL_BIN, config.LABEL_FAMILY])
    raw[data.RAW_LABEL_COL] = (raw[config.ATTACK_COL] != "Benign").astype(int)
    raw["SRC_TO_DST_SECOND_BYTES"] = raw["SRC_TO_DST_SECOND_BYTES"].astype(float)
    raw.loc[0, "SRC_TO_DST_SECOND_BYTES"] = np.inf
    raw.drop(columns=list(drop)).to_csv(tmp_path / config.RAW_FILES["unsw"], index=False)


def test_scan_raw_doc_dung_kieu_cot(tmp_path, monkeypatch):
    _raw_csv(tmp_path, monkeypatch)
    with pytest.warns(UserWarning, match="45 cột"):      # file giả có ít cột hơn bản thật
        out = data.scan_raw("unsw").collect()
    assert out.schema["IPV4_SRC_ADDR"] == pl.String
    assert out.schema[config.ATTACK_COL] == pl.String
    assert out.schema["IN_BYTES"] == pl.Float64
    assert np.isinf(out["SRC_TO_DST_SECOND_BYTES"][0])


def test_scan_raw_bao_loi_khi_sai_ban(tmp_path, monkeypatch):
    _raw_csv(tmp_path, monkeypatch, drop=[config.ATTACK_COL])
    with pytest.raises(ValueError, match="NetFlow v2"):
        data.scan_raw("unsw")


def test_duplicate_ratio_dem_dung_ban_sao():
    df = make_flows(100, n_duplicates=10)        # 10 bản sao, chỉ khác nhau ở row_id
    assert data.duplicate_ratio(df) == pytest.approx(10 / 110)
    assert data.duplicate_ratio(df.iloc[:0]) == 0.0
    assert data.duplicate_ratio(pl.from_pandas(df).lazy()) == pytest.approx(10 / 110)   # đọc lười cho kết quả như pandas


def test_chia_ngan_sach_giu_lop_hiem_va_ty_le():
    counts = {"Benign": 900_000, "A": 300_000, "B": 30_000, "C": 5_000}
    q = data._quotas(counts, 200_000, min_per_class=10_000)
    assert sum(q.values()) == 200_000
    assert q["C"] == 5_000                        # lớp hiếm: giữ hết
    assert q["B"] == 10_000                       # chia theo tỉ lệ được quá ít → nhận mức sàn
    assert q["Benign"] == 3 * q["A"]              # các lớp lớn giữ nguyên tỉ lệ 3 : 1


def test_chia_ngan_sach_tong_luon_dung():
    counts = {"a": 1_234_567, "b": 98_765, "c": 43_210, "d": 9_999, "e": 777, "f": 3}
    for n_total in (50_000, 77_777, 123_457, 500_001):
        q = data._quotas(counts, n_total, min_per_class=10_000)
        assert sum(q.values()) == n_total
        assert all(min(c, 10_000) <= q[k] <= c for k, c in counts.items())
    small = {"a": 50, "b": 500, "c": 5_000}
    assert data._quotas(small, 10_000, min_per_class=100) == small                    # đủ ngân sách: giữ hết
    assert data._quotas(small, 600, min_per_class=10_000) == {"a": 50, "b": 275, "c": 275}   # sàn vượt ngân sách


def test_subsample_stratified_giu_lop_hiem_va_dung_dong(tmp_path):
    df = make_flows(3000, n_duplicates=0)
    df.loc[df.index[::150], config.ATTACK_COL] = "Worms"          # 20 dòng: lớp hiếm
    df.to_csv(tmp_path / "flows.csv", index=False)
    lf = pl.scan_csv(tmp_path / "flows.csv")

    out = data.subsample_stratified(lf, 1000, min_per_class=100)
    assert len(out) == 1000
    assert out.attrs["subsample"]["Worms"] == (20, 20)
    assert set(df.loc[df[config.ATTACK_COL] == "Worms", config.ID_COL]) <= set(out[config.ID_COL])
    assert out[config.ATTACK_COL].value_counts().drop("Worms").min() >= 100
    assert out[config.ID_COL].is_monotonic_increasing             # giữ thứ tự dòng của file gốc
    src = df.set_index(config.ID_COL).loc[out[config.ID_COL]]     # mỗi dòng lấy ra khớp đúng dòng gốc
    pd.testing.assert_frame_equal(out.set_index(config.ID_COL), src, check_dtype=False)

    again = data.subsample_stratified(lf, 1000, min_per_class=100)
    other = data.subsample_stratified(lf, 1000, min_per_class=100, seed=1)
    assert again[config.ID_COL].tolist() == out[config.ID_COL].tolist()
    assert other[config.ID_COL].tolist() != out[config.ID_COL].tolist()
    assert len(data.subsample_stratified(lf, 10_000)) == 3000     # ngân sách đủ: giữ toàn bộ


def test_clean_dien_0_va_bo_dong_thieu_nhan():
    df = make_flows(50, n_duplicates=0)
    df.loc[1, "SRC_TO_DST_SECOND_BYTES"] = np.nan
    df.loc[2, "SRC_TO_DST_SECOND_BYTES"] = -np.inf
    df.loc[3, config.ATTACK_COL] = None
    out, stats = data.clean(df)
    assert len(out) == 49 and stats["n_dropped_no_label"] == 1
    assert stats["n_inf"] == 1 and stats["n_nan"] == 1
    assert stats["inf_by_col"] == {"SRC_TO_DST_SECOND_BYTES": 1}
    assert not out.select_dtypes("number").isna().any().any()
    assert (out.loc[out[config.ID_COL].isin([1, 2]), "SRC_TO_DST_SECOND_BYTES"] == 0).all()


def test_file_anh_xa_nhan_hop_le():
    mapping = config.load_yaml("label_mapping")
    families = set(mapping["families"])
    assert config.BENIGN in families
    assert set(mapping["common_families"]) <= families
    for dataset in config.DATASETS:
        assert set(mapping[dataset].values()) <= families, dataset
        assert config.BENIGN in mapping[dataset].values(), dataset


@needs_impl
def test_clean_bo_cot_ro_ri_va_inf():
    df = make_flows(100, n_duplicates=0)
    df["IN_BYTES"] = df["IN_BYTES"].astype(float)
    df.loc[0, "IN_BYTES"] = np.inf
    out, stats = data.clean(df)
    assert not set(LEAKY) & set(out.columns)
    assert not np.isinf(out.select_dtypes("number").to_numpy(dtype=float)).any()
    assert {"n_rows", "n_inf", "n_nan", "duplicate_ratio"} <= set(stats)


@needs_impl
def test_map_labels_tao_dung_cot():
    df = make_flows(200, n_duplicates=0).drop(columns=[config.LABEL_BIN, config.LABEL_FAMILY])
    out = data.map_labels(df, "unsw")
    benign = out[config.ATTACK_COL] == "Benign"
    assert (out.loc[benign, config.LABEL_BIN] == 0).all()
    assert (out.loc[~benign, config.LABEL_BIN] == 1).all()
    assert (out.loc[benign, config.LABEL_FAMILY] == config.BENIGN).all()


def test_map_labels_khong_phan_biet_hoa_thuong_va_khoang_trang():
    df = pd.DataFrame({config.ATTACK_COL: [" exploits ", "DOS", "benign", "Worms"], "IN_BYTES": [1.0, 2.0, 3.0, 4.0]})
    out = data.map_labels(df, "unsw")
    assert out[config.LABEL_FAMILY].tolist() == ["exploit-web", "dos", config.BENIGN, "bot-backdoor"]
    assert out[config.LABEL_BIN].tolist() == [1, 1, 0, 1]
    assert out[config.ATTACK_COL].tolist() == df[config.ATTACK_COL].tolist()   # giữ nguyên tên gốc
    assert config.LABEL_FAMILY not in df.columns                               # không sửa df đầu vào


def test_map_labels_liet_ke_du_cac_nhan_la():
    df = pd.DataFrame({config.ATTACK_COL: ["Benign", "Lạ 1", "Lạ 2", "Lạ 1", None]})
    with pytest.raises(ValueError, match="Lạ 1") as err:
        data.map_labels(df, "unsw")
    assert "Lạ 2" in str(err.value) and "<trống>" in str(err.value)


def test_map_labels_canh_bao_khi_lech_label_goc():
    df = pd.DataFrame({config.ATTACK_COL: ["Benign", "DoS"], data.RAW_LABEL_COL: [1, 1]})
    with pytest.warns(UserWarning, match="1 dòng"):
        data.map_labels(df, "unsw")


@needs_impl
def test_map_labels_bao_loi_khi_gap_nhan_la():
    df = make_flows(50, n_duplicates=0).drop(columns=[config.LABEL_BIN, config.LABEL_FAMILY])
    df.loc[0, config.ATTACK_COL] = "Nhãn chưa có trong file ánh xạ"
    with pytest.raises(ValueError):
        data.map_labels(df, "unsw")


@needs_impl
def test_feature_columns_khong_co_cot_ro_ri_va_nhan():
    cols = preprocessing.feature_columns(make_flows(50))
    for col in [*LEAKY, *preprocessing.NON_FEATURE_COLS]:
        assert col not in cols


@needs_impl
def test_feature_columns_bo_duoc_nhom_shortcut():
    cols = preprocessing.feature_columns(make_flows(50), exclude_groups=("ttl", "port"))
    assert not {"MIN_TTL", "MAX_TTL", "L4_DST_PORT"} & set(cols)


@needs_impl
def test_preprocessor_tra_ve_khi_chua_fit():
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    for kind in ("tree", "distance"):
        with pytest.raises(NotFittedError):
            check_is_fitted(preprocessing.build_preprocessor(kind=kind))
