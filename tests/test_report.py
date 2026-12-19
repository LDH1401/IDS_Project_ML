"""Kiểm tra phần tổng hợp kết quả (B15): bảng theo kịch bản của make report và biểu đồ sụt giảm S1 → S4."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, plots

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "06_make_tables_figures.py"


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location("make_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bang_theo_kich_ban(report):
    rows = [("cic2018", "xgb", "S1", 0.9), ("unsw", "xgb", "S1", 0.8), ("unsw", "xgb", "S3-dos", 0.2),
            ("unsw", "xgb", "S3-recon", 0.6), ("unsw", "hybrid", "S1", 0.7), ("unsw", "lr", "S4", 0.1),
            ("unsw", "xgb-none", "S1", 0.5)]
    table = pd.DataFrame(rows, columns=["dataset", "model", "scenario", "macro_f1"])
    table["scenario_group"] = table["scenario"].str.split("-").str[0]
    wide = report.by_scenario(table, "macro_f1")
    # thứ tự: bộ theo config.DATASETS, mô hình theo MAIN_MODELS; biến thể như xgb-none không vào bảng chính
    assert list(wide.index) == [("unsw", "lr"), ("unsw", "xgb"), ("unsw", "hybrid"), ("cic2018", "xgb")]
    assert list(wide.columns) == list(plots.SCENARIO_ORDER)
    assert wide.loc[("unsw", "xgb"), "S3"] == pytest.approx(0.4)          # S3: trung bình các họ bị giấu
    assert np.isnan(wide.loc[("unsw", "xgb"), "S2"])


def test_gian_nhan_quanh_tam():
    # hai nhãn sát nhau được giãn ra đều hai phía của tâm hai điểm; nhãn đứng riêng giữ nguyên
    placed = plots._spread_centered([(0.31, "b"), (0.30, "a"), (0.9, "c")], gap=0.1)
    assert [p[1] for p in placed] == ["a", "b", "c"]
    assert [p[0] for p in placed] == pytest.approx([0.255, 0.355, 0.9])
    # không đẩy nhãn xuống dưới đáy trục
    placed = plots._spread_centered([(0.0, "a"), (0.0, "b")], gap=0.1, low=0.0)
    assert [p[0] for p in placed] == pytest.approx([0.0, 0.1])


def test_ve_sut_giam_theo_kich_ban():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = pd.MultiIndex.from_product([config.DATASETS, ["lr", "xgb", "iforest", "hybrid"]],
                                       names=["dataset", "model"])
    rng = np.random.default_rng(0)
    dr = pd.DataFrame(rng.uniform(0.1, 1, (len(index), 4)), index=index, columns=list(plots.SCENARIO_ORDER))
    fpr = pd.DataFrame(rng.uniform(1e-4, 0.5, (len(index), 4)), index=index, columns=list(plots.SCENARIO_ORDER))
    fpr.iloc[0, 3] = 0.0                                                   # FPR bằng 0 vẫn vẽ được trên trục log
    fig = plots.plot_scenario_drop({"Detection Rate": dr, "FPR": fpr}, {"unsw": "UNSW"}, {"S4": "S4\nbộ kia"},
                                   log_metrics=("FPR",))
    axes = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left") for ax in axes] == ["UNSW · Detection Rate", "cic2018 · Detection Rate",
                                                         "UNSW · FPR", "cic2018 · FPR"]
    assert [ax.get_yscale() for ax in axes] == ["linear", "linear", "log", "log"]
    for ax in axes:
        assert len(ax.lines) == 4                                          # mỗi mô hình một đường
        assert {t.get_text() for t in ax.texts} == {"XGBoost", "Isolation Forest", "Hệ lai"}
    for ax in axes[2:]:                                                    # hàng dưới mang nhãn trục hoành chung
        assert [t.get_text() for t in ax.get_xticklabels()] == ["S1", "S2", "S3", "S4\nbộ kia"]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["XGBoost", "Isolation Forest", "Hệ lai",
                                                                  "các mô hình khác"]
    plt.close(fig)
