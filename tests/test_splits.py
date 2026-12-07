"""Kiểm tra cách chia dữ liệu (B4): không rò rỉ giữa train và test, zero-day đúng nghĩa, S4 đúng quy ước."""
import pandas as pd
import pytest
from helpers import content_columns, make_flows, needs_impl

from src import config, data, splits


def _rows(df, mask):
    return set(df.loc[mask, content_columns(df)].itertuples(index=False, name=None))


@needs_impl
def test_s1_gan_gia_tri_cho_moi_dong():
    df = make_flows()
    split = splits.make_s1(df)
    assert split.index.equals(df.index)
    assert set(split.unique()) <= {"train", "test"}


@needs_impl
def test_s2_khong_co_dong_trung_giua_train_va_test():
    df = make_flows()
    split = splits.make_s2(df)
    assert set(split.unique()) <= set(config.SPLIT_VALUES)
    assert not _rows(df, split == "train") & _rows(df, split == "test")


@needs_impl
def test_s3_ho_bi_giau_khong_xuat_hien_khi_train():
    df = make_flows()
    split = splits.make_s3(df, held_out_family="dos")
    is_dos = df[config.LABEL_FAMILY] == "dos"
    assert not split[is_dos].isin(["train", "cal"]).any()
    assert (split[is_dos] == "test").any()


@needs_impl
def test_tap_hieu_chuan_chi_gom_benign():
    df = make_flows()
    split = splits.add_calibration(splits.make_s2(df), df)
    assert (split == "cal").any()
    assert (df.loc[split == "cal", config.LABEL_FAMILY] == config.BENIGN).all()


def test_s1_chia_phan_tang_theo_ho():
    df = make_flows()
    split = splits.make_s1(df, test_size=0.3)
    n_test = (split == "test").groupby(df[config.LABEL_FAMILY]).sum()
    for family, n in df[config.LABEL_FAMILY].value_counts().items():
        assert n_test[family] == round(0.3 * n)


def test_khoa_khu_trung_lap_la_dac_trung_va_ho():
    df = make_flows(200, n_duplicates=0)
    base = df[df[config.LABEL_FAMILY] == "dos"].iloc[[0]]
    variants = pd.concat([
        base.assign(IPV4_SRC_ADDR="192.168.9.9", L4_SRC_PORT=4444),   # chỉ khác IP, cổng nguồn: bản trùng
        base.assign(Attack="DDoS"),                                    # khác tên gốc nhưng cùng họ: bản trùng
        base.assign(label_family="recon", Attack="Reconnaissance"),    # cùng đặc trưng, khác họ: giữ lại
    ])
    df = pd.concat([df, variants], ignore_index=True).assign(row_id=lambda d: range(len(d)))
    dup = splits.duplicated(df)
    assert not dup[:200].any()
    assert dup[200:].tolist() == [True, True, False]


def test_s3_benign_chia_giong_s2_va_cac_ho_khac_chi_o_train():
    df = make_flows()
    family = df[config.LABEL_FAMILY]
    s2 = splits.add_calibration(splits.make_s2(df), df)
    s3 = splits.add_calibration(splits.make_s3(df, "dos"), df)
    benign = family == config.BENIGN
    assert s3[benign].equals(s2[benign])                   # cùng train / cal / test / drop
    others = ~benign & (family != "dos") & (s3 != "drop")
    assert (s3[others] == "train").all()
    assert set(s3[family == "dos"]) <= {"test", "drop"}


def test_s4_moi_dong_khong_trung_deu_la_train():
    df = make_flows()
    split = splits.make_s4(df)
    assert ((split == "drop").to_numpy() == splits.duplicated(df)).all()
    assert set(split.unique()) == {"train", "drop"}


def test_add_calibration_dung_ty_le_va_khong_dong_den_test():
    df = make_flows()
    before = splits.make_s2(df)
    original = before.copy()
    split = splits.add_calibration(before, df, cal_frac=0.2)
    assert before.equals(original)                          # không sửa Series truyền vào
    n_pool = ((before == "train") & (df[config.LABEL_FAMILY] == config.BENIGN)).sum()
    assert (split == "cal").sum() == round(0.2 * n_pool)
    untouched = before != "train"
    assert split[untouched].equals(before[untouched])


def test_cach_chia_co_dinh_theo_seed():
    df = make_flows()
    assert splits.make_s2(df, seed=1).equals(splits.make_s2(df, seed=1))
    assert not splits.make_s2(df, seed=1).equals(splits.make_s2(df, seed=2))


def test_bao_loi_khi_tham_so_sai():
    df = make_flows()
    for family in (config.BENIGN, "bruteforce"):           # Benign, hoặc họ không có trong dữ liệu
        with pytest.raises(ValueError):
            splits.make_s3(df, family)
    with pytest.raises(ValueError):
        splits.make_s1(df, test_size=1.5)
    with pytest.raises(ValueError):
        splits.add_calibration(splits.make_s4(df), df, cal_frac=0)


def test_load_scenario_s4_lay_test_tu_bo_con_lai(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "SPLITS_DIR", tmp_path / "splits")
    unsw = make_flows(40, seed=1, n_duplicates=0)
    cic = make_flows(30, seed=2, n_duplicates=0)
    data.save_processed(unsw, "unsw")
    data.save_processed(cic, "cic2018")
    splits.save_split(pd.Series(["train"] * 30 + ["cal"] * 5 + ["drop"] * 5, index=unsw.index), unsw, "unsw", "S4")
    splits.save_split(pd.Series(["train"] * 25 + ["drop"] * 5, index=cic.index), cic, "cic2018", "S4")

    parts = splits.load_scenario("unsw", "S4")
    assert len(parts["train"]) == 30
    assert len(parts["cal"]) == 5
    assert set(parts["test"][config.ID_COL]) == set(cic[config.ID_COL].iloc[:25])
    assert splits.available_scenarios("unsw") == ["S4"]


def test_save_split_tu_choi_gia_tri_la(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS_DIR", tmp_path)
    df = make_flows(10, n_duplicates=0)
    with pytest.raises(ValueError):
        splits.save_split(pd.Series(["train"] * 9 + ["validation"], index=df.index), df, "unsw", "S1")
