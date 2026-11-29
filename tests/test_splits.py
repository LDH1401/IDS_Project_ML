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
