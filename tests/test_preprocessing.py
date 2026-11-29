"""Kiểm tra làm sạch, ánh xạ nhãn và tiền xử lý (A2, A4, A5)."""
import numpy as np
import pytest
from helpers import make_flows, needs_impl

from src import config, data, preprocessing

LEAKY = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"]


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
