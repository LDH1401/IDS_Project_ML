"""Kiểm tra hệ lai 2 tầng (B7)."""
import numpy as np
import pytest

from src import config, evaluate
from src.models import hybrid


def test_combine_da_lop_va_khong_cat_chuoi():
    # Dùng mảng chuỗi ngắn ('<U6') để chắc chắn không bị cắt cụt khi gán 'unknown' (7 ký tự)
    clf_pred = np.array(["dos", "benign", "benign", "recon"])
    pvalues = np.array([0.80, 0.005, 0.25, 0.90])
    out = hybrid.combine(clf_pred, pvalues, alpha=0.01)
    assert out.tolist() == ["dos", config.UNKNOWN, config.BENIGN, "recon"]


def test_combine_s4_nhi_phan():
    clf_pred = np.array([0, 0, 1, 1], dtype=np.int8)
    pvalues = np.array([0.01, 0.02, 0.99, 0.001])
    out = hybrid.combine(clf_pred, pvalues, alpha=0.01, benign_label=0, unknown_label=1)
    assert out.tolist() == [1, 0, 1, 1]


def test_combine_tinh_don_dieu_detection_rate():
    y_true = np.array(["benign", "benign", "dos", "bruteforce", "bruteforce"])
    clf_pred = np.array(["benign", "benign", "dos", "benign", "benign"])
    pvalues = np.array([0.50, 0.005, 0.90, 0.002, 0.40])
    hyb = hybrid.combine(clf_pred, pvalues, alpha=0.01)

    assert evaluate.detection_rate(y_true, hyb) >= evaluate.detection_rate(y_true, clf_pred)
    assert evaluate.detection_rate(y_true, clf_pred) == pytest.approx(1 / 3)
    assert evaluate.detection_rate(y_true, hyb) == pytest.approx(2 / 3)


def test_combine_dau_vao_sai_bao_loi():
    with pytest.raises(ValueError):
        hybrid.combine(["benign"], [0.1, 0.2])
    with pytest.raises(ValueError):
        hybrid.combine(["benign"], [np.nan])
    with pytest.raises(ValueError):
        hybrid.combine(["benign"], [0.1], alpha=0.0)


def test_combine_filter_first_ba_nhanh_va_khong_cat_chuoi():
    clf_pred = np.array(["dos", "dos", "benign", "benign"])
    pvalues = np.array([0.80, 0.005, 0.002, 0.25])
    out = hybrid.combine_filter_first(clf_pred, pvalues, alpha=0.01)
    assert out.tolist() == [config.BENIGN, "dos", config.UNKNOWN, config.BENIGN]


def test_combine_filter_first_nhi_phan_va_dau_vao_sai():
    clf_pred = np.array([1, 1, 0, 0], dtype=np.int8)
    pvalues = np.array([0.50, 0.01, 0.005, 0.90])
    out = hybrid.combine_filter_first(clf_pred, pvalues, alpha=0.01, benign_label=0, unknown_label=1)
    assert out.tolist() == [0, 1, 1, 0]

    with pytest.raises(ValueError):
        hybrid.combine_filter_first(["benign"], [0.1, 0.2])
    with pytest.raises(ValueError):
        hybrid.combine_filter_first(["benign"], [np.nan])
    with pytest.raises(ValueError):
        hybrid.combine_filter_first(["benign"], [0.1], alpha=1.5)
