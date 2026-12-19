"""Style và lưu hình dùng chung, để mọi hình trong báo cáo và slide đồng bộ.  Phụ trách: B

Đã viết sẵn: COLORS, setup_style, save_fig. Nhóm tự cài đặt: các hàm vẽ cụ thể.
matplotlib được import bên trong hàm để module nhẹ khi chưa cần vẽ.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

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
# Màu cố định cho ba mô hình bị tấn công ở A12 (ba ô đầu của bảng màu tham chiếu, đạt kiểm tra mù màu cho mọi cặp)
MODEL_COLORS = {"xgb": "#257de0", "rf": "#f47230", "svm": "#00b894"}
MODEL_NAMES = {"xgb": "XGBoost", "rf": "RF", "svm": "SVM"}
TEXT_INK, TEXT_INK2, GRID_INK = "#191919", "#666666", "#e7e7e7"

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


def plot_recall_vs_eps(table, dataset_names: dict | None = None, threat_names: dict | None = None):
    """Recall (Detection Rate) theo ε, mỗi mô hình một đường; nét liền = greedy, nét đứt = ngẫu nhiên.  (A12)

    table: mỗi dòng một (dataset, threat, model, attack, eps) với cột recall, ví dụ
    results/metrics/a12_recall-vs-eps.csv. Mỗi bộ dữ liệu một hàng ô, mỗi threat model một cột ô. Tên mô hình ghi
    ở cuối đường greedy. dataset_names, threat_names: tên hiển thị. Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    datasets = [d for d in config.DATASETS if d in set(table["dataset"])] or sorted(set(table["dataset"]))
    threats = list(dict.fromkeys(table["threat"]))
    models = [m for m in MODEL_COLORS if m in set(table["model"])]
    models += sorted(set(table["model"]) - set(models))
    styles = {"greedy": "-", "random": "--"}
    fig, axes = plt.subplots(len(datasets), len(threats), figsize=(5.2 * len(threats), 3.6 * len(datasets)),
                             sharex=True, sharey=True, squeeze=False)
    for i, dataset in enumerate(datasets):
        for j, threat in enumerate(threats):
            ax = axes[i, j]
            part = table[(table["dataset"] == dataset) & (table["threat"] == threat)]
            ends = []
            for model in models:
                color = MODEL_COLORS.get(model, TEXT_INK2)
                for attack, style in styles.items():
                    line = part[(part["model"] == model) & (part["attack"] == attack)].sort_values("eps")
                    if line.empty:
                        continue
                    ax.plot(line["eps"], line["recall"], style, color=color, lw=2, marker="o", ms=5,
                            markeredgecolor="white", markeredgewidth=1, zorder=3 if attack == "greedy" else 2)
                    if attack == "greedy":
                        ends.append((line["recall"].iloc[-1], MODEL_NAMES.get(model, model), line["eps"].iloc[-1]))
            for y, name, x in _spread(ends, gap=0.055, low=0.0, high=1.0):
                ax.annotate(name, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                            color=TEXT_INK, fontsize=9)
            eps = sorted(set(part["eps"]))
            ax.set_xticks(eps, [f"{e:g}" for e in eps])
            ax.set_ylim(-0.02, 1.05)
            ax.grid(axis="y", color=GRID_INK, alpha=1)
            ax.grid(axis="x", visible=False)
            ax.tick_params(colors=TEXT_INK2, length=0)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#c2c2c2")
            name = (dataset_names or {}).get(dataset, dataset)
            ax.set_title(f"{name} · {(threat_names or {}).get(threat, threat)}", loc="left", fontsize=10,
                         color=TEXT_INK)
            if j == 0:
                ax.set_ylabel("Recall sau tấn công", color=TEXT_INK2)
            if i == len(datasets) - 1:
                ax.set_xlabel("ε (tỉ lệ tăng tối đa của mỗi cột)", color=TEXT_INK2)
            ax.margins(x=0.14)
    handles = [Line2D([], [], color=MODEL_COLORS.get(m, TEXT_INK2), lw=2, label=MODEL_NAMES.get(m, m))
               for m in models]
    handles += [Line2D([], [], color=TEXT_INK2, lw=2, ls=style, label=f"tấn công {name}")
                for name, style in (("greedy", "-"), ("ngẫu nhiên", "--"))]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return fig


DEFENSE_NAMES = {"baseline": "mô hình gốc", "adversarial-training": "adversarial training",
                 "noise": "nhiễu ngẫu nhiên", "squeeze": "feature squeezing", "drop-settable": "bỏ TTL, cửa sổ TCP"}


def plot_defenses(table, recall_col: str, dataset_names: dict | None = None,
                  recall_name: str = "Recall dưới tấn công"):
    """Đánh đổi của các cách phòng vệ: Recall dưới tấn công và FPR khi chưa tấn công.  (A13)

    table: mỗi dòng một mô hình với cột dataset, defense, round, fpr và recall_col, ví dụ
    results/metrics/a13_defenses.csv. Mỗi bộ dữ liệu một hàng ô: trái là recall_col (tiêu đề recall_name), phải là
    FPR; mỗi mô hình một thanh theo thứ tự dòng của table, các cách phòng vệ cách nhau một khoảng, mô hình gốc màu
    xám, đường chấm là mức của mô hình gốc. Thanh gần bằng 0 có nhãn giá trị để không bị tưởng là thiếu. Trả về
    Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    datasets = [d for d in config.DATASETS if d in set(table["dataset"])] or sorted(set(table["dataset"]))
    first = table[table["dataset"] == datasets[0]]
    labels = [DEFENSE_NAMES.get(d, d) + (f" · vòng {r}" if r else "") for d, r in zip(first["defense"], first["round"])]
    y, gap = [], 0.0
    for k, defense in enumerate(first["defense"]):
        gap += 0.6 if k and defense != first["defense"].iloc[k - 1] else 0.0
        y.append(k + gap)
    panels = ((recall_col, recall_name, 1.0), ("fpr", "FPR khi chưa tấn công", None))
    fig, axes = plt.subplots(len(datasets), 2, figsize=(11, (0.32 * y[-1] + 1.4) * len(datasets)), squeeze=False)
    for i, dataset in enumerate(datasets):
        part = table[table["dataset"] == dataset]
        if list(part["defense"]) != list(first["defense"]) or list(part["round"]) != list(first["round"]):
            raise ValueError("Mọi bộ dữ liệu phải có cùng các mô hình, cùng thứ tự")
        colors = ["#9a9a9a" if d == "baseline" else MODEL_COLORS["xgb"] for d in part["defense"]]
        for j, (col, name, top) in enumerate(panels):
            ax = axes[i, j]
            ax.barh(y, part[col], color=colors, height=0.72)
            base = part.loc[part["defense"] == "baseline", col]
            if len(base):                                   # mức của mô hình gốc, để so từng thanh
                ax.axvline(base.iloc[0], color="#9a9a9a", lw=1, ls=":", zorder=0)
            right = top if top else part[col].max() * 1.15
            for value, position in zip(part[col], y):
                if value < 0.02 * right:
                    ax.annotate(f"{value:.0%}" if top else f"{value:.2%}", (value, position), xytext=(4, 0),
                                textcoords="offset points", va="center", color=TEXT_INK2, fontsize=9)
            ax.set_yticks(y, labels if j == 0 else [""] * len(y))
            ax.invert_yaxis()
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0 if top else 2))
            ax.set_xlim(0, right)
            ax.grid(axis="x", color=GRID_INK, alpha=1)
            ax.grid(axis="y", visible=False)
            ax.tick_params(colors=TEXT_INK2, length=0)
            ax.tick_params(axis="y", colors=TEXT_INK)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#c2c2c2")
            ax.set_title(f"{(dataset_names or {}).get(dataset, dataset)} · {name}", loc="left", fontsize=10,
                         color=TEXT_INK)
    fig.tight_layout()
    return fig


def _spread(points: list[tuple], gap: float, low: float = -np.inf, high: float = np.inf) -> list[tuple]:
    """Giãn các nhãn (y, ...) theo trục tung để hai nhãn cách nhau ít nhất gap, giữ thứ tự, không vượt high."""
    points = sorted(points, key=lambda p: p[0])
    ys = [max(p[0], low) for p in points]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap)
    if ys and ys[-1] > high:
        ys[-1] = high
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - gap)
    return [(y, *p[1:]) for y, p in zip(ys, points)]
