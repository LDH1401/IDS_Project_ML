"""Kiểm tra làm sạch, lấy mẫu, ánh xạ nhãn và tiền xử lý (A2, A4, A5, B1)."""
import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from helpers import make_flows, needs_impl
from sklearn.base import clone

from src import config, data, preprocessing, splits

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


def test_sample_stratified_tren_dataframe():
    df = make_flows(3000, n_duplicates=0).set_index(np.arange(5000, 8000))   # index không bắt đầu từ 0
    df.loc[df.index[::150], config.LABEL_FAMILY] = "other"                    # 20 dòng: lớp hiếm
    counts = df[config.LABEL_FAMILY].value_counts().to_dict()

    out = data.sample_stratified(df, 1000, min_per_class=100)
    assert len(out) == 1000
    assert out[config.LABEL_FAMILY].value_counts().to_dict() == data._quotas(counts, 1000, 100)
    assert (out[config.LABEL_FAMILY] == "other").sum() == 20                  # lớp hiếm: giữ hết
    assert out.index.is_monotonic_increasing                                  # giữ thứ tự và index gốc
    pd.testing.assert_frame_equal(out, df.loc[out.index])

    assert data.sample_stratified(df, 1000, min_per_class=100).index.equals(out.index)
    assert not data.sample_stratified(df, 1000, min_per_class=100, seed=1).index.equals(out.index)
    assert len(data.sample_stratified(df, 10_000)) == 3000                    # ngân sách đủ: giữ toàn bộ
    binary = data.sample_stratified(df, 500, by=config.LABEL_BIN, min_per_class=100)   # nhãn số
    assert len(binary) == 500 and binary[config.LABEL_BIN].value_counts().min() >= 100
    with pytest.raises(ValueError, match="trống"):
        data.sample_stratified(df.assign(label_family=None), 100)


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


def _xy(n: int = 600, seed: int = 0):
    """Đặc trưng và nhãn họ của dữ liệu giả, không có bản trùng."""
    df = make_flows(n, seed=seed, n_duplicates=0)
    return df[preprocessing.feature_columns(df)], df[config.LABEL_FAMILY]


def test_feature_columns_bo_dung_tung_nhom_shortcut():
    df = make_flows(50)
    full = preprocessing.feature_columns(df)
    for group, cols in config.load_yaml("features")["shortcut_candidates"].items():
        assert preprocessing.feature_columns(df, exclude_groups=(group,)) == [c for c in full if c not in cols], group
    with pytest.raises(ValueError, match="khong-co"):
        preprocessing.feature_columns(df, exclude_groups=("ttl", "khong-co"))


def test_feature_columns_trung_khoa_khu_trung_lap():
    """File chia khử trùng lặp theo đúng các cột mô hình nhìn thấy, cộng label_family (splits.dedup_columns)."""
    df = make_flows(50)
    assert preprocessing.feature_columns(df) + [config.LABEL_FAMILY] == splits.dedup_columns(df)


def test_feature_columns_bao_loi_cot_khong_phai_so():
    with pytest.raises(ValueError, match="GHI_CHU"):
        preprocessing.feature_columns(make_flows(20).assign(GHI_CHU="x"))


def test_preprocessor_tree_giu_nguyen_cot_so_one_hot_cot_phan_loai():
    X, y = _xy()
    out = preprocessing.build_preprocessor("tree").fit_transform(X, y)
    assert isinstance(out, pd.DataFrame) and out.index.equals(X.index)
    numeric = [c for c in X.columns if c not in ("PROTOCOL", "L7_PROTO")]
    pd.testing.assert_frame_equal(out[numeric], X[numeric], check_dtype=False)
    onehot = ["PROTOCOL_6", "PROTOCOL_17", "L7_PROTO_5", "L7_PROTO_7", "L7_PROTO_91"]
    assert sorted(set(out.columns) - set(numeric)) == sorted(onehot)
    assert (out[onehot].sum(axis=1) == 2).all()            # mỗi cột phân loại bật đúng một cột one-hot


def test_preprocessor_tree_chan_gia_tri_vuot_float32():
    # CIC-2018 có SRC_TO_DST_SECOND_BYTES tới 6,6e304: ép về float32 (cây của sklearn, XGBoost) thành vô cực
    X, y = _xy()
    X.loc[X.index[0], "SRC_TO_DST_SECOND_BYTES"] = 6.6e304
    out = preprocessing.build_preprocessor("tree").fit_transform(X, y)
    assert out["SRC_TO_DST_SECOND_BYTES"].iloc[0] == preprocessing.FLOAT32_MAX
    assert np.isfinite(out.to_numpy(dtype=np.float32)).all()
    pd.testing.assert_series_equal(out["SRC_TO_DST_SECOND_BYTES"].iloc[1:], X["SRC_TO_DST_SECOND_BYTES"].iloc[1:])


def test_preprocessor_tree_khong_one_hot_giu_phan_nguyen_ma_giao_thuc():
    # one_hot=False (TabPFN, A14): đúng các cột đầu vào; PROTOCOL, L7_PROTO lấy phần nguyên; vẫn chặn FLOAT32_MAX
    X, y = _xy()
    X.loc[X.index[:100], "L7_PROTO"] = 7.178
    X.loc[X.index[0], "SRC_TO_DST_SECOND_BYTES"] = 6.6e304
    out = preprocessing.build_preprocessor("tree", one_hot=False).fit_transform(X, y)
    assert sorted(out.columns) == sorted(X.columns)
    for col in ("PROTOCOL", "L7_PROTO"):
        assert (out[col].to_numpy() == np.floor(X[col].to_numpy())).all()
    assert out["SRC_TO_DST_SECOND_BYTES"].iloc[0] == preprocessing.FLOAT32_MAX
    rest = [c for c in X.columns if c not in ("PROTOCOL", "L7_PROTO", "SRC_TO_DST_SECOND_BYTES")]
    pd.testing.assert_frame_equal(out[rest], X[rest], check_dtype=False)
    with pytest.raises(ValueError, match="one_hot"):
        preprocessing.build_preprocessor("distance", one_hot=False)


def test_preprocessor_distance_log1p_chuan_hoa_theo_train():
    X, y = _xy(600, seed=0)
    X_test, _ = _xy(300, seed=1)
    out = preprocessing.build_preprocessor("distance").fit(X, y).transform(X_test)

    def scaled(test_col, train_col):                       # trung bình, độ lệch chuẩn lấy từ train
        return (test_col - train_col.mean()) / train_col.std(ddof=0)

    np.testing.assert_allclose(out["IN_BYTES"], scaled(np.log1p(X_test["IN_BYTES"]), np.log1p(X["IN_BYTES"])))
    np.testing.assert_allclose(out["MIN_TTL"], scaled(X_test["MIN_TTL"], X["MIN_TTL"]))     # cột mã: không log1p
    onehot = out.filter(regex="^(PROTOCOL|L7_PROTO)_")
    assert onehot.shape[1] == 5 and set(np.unique(onehot)) == {0.0, 1.0}                    # one-hot: không chuẩn hoá


def test_preprocessor_l7_lay_phan_nguyen_gop_gia_tri_hiem_va_gia_tri_moi(monkeypatch):
    monkeypatch.setattr(preprocessing, "RARE_MIN_FREQUENCY", 0.01)       # 600 dòng: dưới 6 dòng là hiếm
    X, y = _xy()
    X.loc[X.index[:100], "L7_PROTO"] = 7.178                              # HTTP.Amazon: phần nguyên 7 là HTTP
    X.loc[X.index[:3], "L7_PROTO"] = 222.0                                 # chỉ 3 dòng: giá trị hiếm
    pre = preprocessing.build_preprocessor("distance").fit(X, y)
    l7 = [c for c in pre.get_feature_names_out() if c.startswith("L7_PROTO_")]
    assert l7 == ["L7_PROTO_5", "L7_PROTO_7", "L7_PROTO_91", "L7_PROTO_infrequent_sklearn"]

    new = X.iloc[:3].copy()
    new["L7_PROTO"] = [7.5, 222.0, 999.0]                                  # 999: chưa gặp lúc train
    assert pre.transform(new)[l7].to_numpy().tolist() == [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]]


@pytest.mark.parametrize("select_by", preprocessing.SELECT_METHODS)
def test_preprocessor_chon_dung_dac_trung_co_ich(select_by, monkeypatch):
    monkeypatch.setattr(preprocessing, "SELECT_MAX_ROWS", 300)           # điểm tính trên mẫu con 300 dòng
    X, y = _xy()
    X["IN_BYTES"] = np.where(y == config.BENIGN, 100, 5000)               # cột duy nhất liên quan tới nhãn
    out = preprocessing.build_preprocessor("tree", select_k=3, select_by=select_by).fit_transform(X, y)
    assert out.shape == (len(X), 3) and "IN_BYTES" in out.columns


def test_preprocessor_select_k_can_nhan_pca_thi_khong():
    X, y = _xy()
    with pytest.raises(ValueError, match="nhãn"):
        preprocessing.build_preprocessor("distance", select_k=5).fit(X)   # fit không nhãn như bộ phát hiện bất thường
    assert preprocessing.build_preprocessor("distance", pca_components=3).fit_transform(X).shape == (len(X), 3)
    out = preprocessing.build_preprocessor("distance", select_k=8, pca_components=2).fit_transform(X, y)
    assert list(out.columns) == ["pca0", "pca1"]


@pytest.mark.parametrize("kwargs", [{"kind": "cay"}, {"select_by": "chi2"}, {"select_k": 0},
                                    {"kind": "tree", "pca_components": 2}])
def test_preprocessor_bao_loi_tham_so_sai(kwargs):
    with pytest.raises(ValueError):
        preprocessing.build_preprocessor(**kwargs)


def test_preprocessor_bao_loi_gia_tri_am():
    X, y = _xy()
    X.loc[X.index[0], "IN_BYTES"] = -5
    with pytest.raises(ValueError, match="âm"):
        preprocessing.build_preprocessor("distance").fit(X, y)


def test_preprocessor_clone_pickle_va_bo_qua_cot_nhan():
    df = make_flows(600, n_duplicates=0)
    X, y = df[preprocessing.feature_columns(df)], df[config.LABEL_FAMILY]
    pre = clone(preprocessing.build_preprocessor("distance", select_k=10, pca_components=3)).fit(X, y)
    pd.testing.assert_frame_equal(pickle.loads(pickle.dumps(pre)).transform(X), pre.transform(X))

    # Đưa nhầm cả bảng (còn nhãn, IP, Attack) vào: nhãn và định danh không bao giờ thành đặc trưng
    names = preprocessing.build_preprocessor("tree").fit(X, y).get_feature_names_out()
    assert list(preprocessing.build_preprocessor("tree").fit(df, y).get_feature_names_out()) == list(names)
    with pytest.raises(TypeError, match="DataFrame"):
        preprocessing.build_preprocessor("tree").fit(X.to_numpy(), y)
