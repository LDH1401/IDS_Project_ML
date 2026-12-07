"""Style và lưu hình dùng chung, để mọi hình trong báo cáo và slide đồng bộ.  Phụ trách: B

Đã viết sẵn: COLORS, setup_style, save_fig. Nhóm tự cài đặt: các hàm vẽ cụ thể.
matplotlib được import bên trong hàm để module nhẹ khi chưa cần vẽ.
"""
from __future__ import annotations

import re
from pathlib import Path

from src import config

# Màu khớp với sơ đồ trong docs/
COLORS = {
    "A": "#2563EB",
    "B": "#16A34A",
    "benign": "#059669",
    "attack": "#DC2626",
    "unknown": "#EA580C",
}
SCENARIO_ORDER = ("S1", "S2", "S3", "S4")

# Màu cố định cho từng họ tấn công (configs/label_mapping.yaml → families) và từng bộ dữ liệu, để hình
# của mọi notebook so sánh được với nhau. "other" màu xám để không lẫn với màu xanh của benign.
FAMILY_COLORS = {
    "benign": COLORS["benign"],
    "exploit-web": "#ff7f0e",
    "other": "#7f7f7f",
    "recon": "#d62728",
    "dos": "#9467bd",
    "bot-backdoor": "#8c564b",
    "bruteforce": "#e377c2",
}
DATASET_COLORS = {"unsw": "#2563EB", "cic2018": "#D97706"}

_FIG_NAME = re.compile(r"^[abc]\d{1,2}_[a-z0-9-]+$")


def setup_style() -> None:
    """Gọi một lần ở đầu mỗi notebook."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name: str) -> Path:
    """Lưu results/figures/{name}.png. name = "{mã nhiệm vụ}_{nội dung}", ví dụ "a12_recall-vs-eps"."""
    if not _FIG_NAME.match(name):
        raise ValueError(f"{name!r}: tên hình phải có dạng '<mã nhiệm vụ>_<nội-dung>', ví dụ 'b15_s1-s4-drop'")
    path = config.FIGURES_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return path


def plot_scenario_drop(table):
    """Biểu đồ đường macro-F1 theo kịch bản S1 → S4, mỗi mô hình một đường.  (B15)

    table: DataFrame hàng = mô hình, cột = S1..S4. Trả về Figure.
    """
    raise NotImplementedError("B15: plot_scenario_drop")


def plot_recall_vs_eps(table):
    """Recall (Detection Rate) theo ε, mỗi mô hình một đường; nét liền = greedy, nét đứt = ngẫu nhiên.  (A12)"""
    raise NotImplementedError("A12: plot_recall_vs_eps")
