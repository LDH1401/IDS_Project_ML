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
# toniot (C8): ba màu phân biệt được từng cặp với mọi dạng mù màu, tương phản với nền trắng đều trên 3:1.
DATASET_COLORS = {"unsw": "#2563EB", "cic2018": "#D97706", "toniot": "#BE3A8A"}
# Màu cố định cho ba mô hình bị tấn công ở A12 (ba ô đầu của bảng màu tham chiếu, đạt kiểm tra mù màu cho mọi cặp);
# TabPFN (A14) lấy ô thứ tư. Vàng tương phản thấp trên nền trắng (2,05:1) nên đường của nó luôn có nhãn ghi trực tiếp.
# Isolation Forest và hệ lai (B15) lấy ô thứ năm, sáu; bộ ba XGBoost, Isolation Forest, hệ lai đạt kiểm tra mù màu
# cho mọi cặp, hồng tương phản thấp (2,54:1) nên cũng luôn có nhãn ghi trực tiếp.
MODEL_COLORS = {"xgb": "#257de0", "rf": "#f47230", "svm": "#00b894", "tabpfn": "#f2a600", "iforest": "#ee7fac",
                "hybrid": "#008a17"}
MODEL_NAMES = {"xgb": "XGBoost", "rf": "RF", "svm": "SVM", "tabpfn": "TabPFN", "iforest": "Isolation Forest",
               "hybrid": "Hệ lai"}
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


def plot_scenario_drop(tables, dataset_names: dict | None = None, scenario_labels: dict | None = None,
                       highlight: tuple = ("xgb", "iforest", "hybrid"), log_metrics: tuple = ()):
    """Thước đo của các mô hình theo kịch bản S1 → S4, mỗi mô hình một đường.  (B15)

    tables: {tên thước đo: DataFrame hàng = (dataset, model), cột = các kịch bản theo thứ tự}, ví dụ
    {"Detection Rate": ..., "FPR": ...}; một DataFrame thì coi là macro-F1. Mỗi thước đo một hàng ô, mỗi bộ dữ liệu
    một cột ô. Mô hình trong highlight có màu riêng (MODEL_COLORS) và tên ở cuối đường; các mô hình khác là đường
    xám mảnh. log_metrics: thước đo vẽ trục tung thang log (giá trị 0 vẽ ở đáy trục). scenario_labels: nhãn trục
    hoành. Ô trống (NaN) làm đứt đường. Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    if not isinstance(tables, dict):
        tables = {"macro-F1": tables}
    metrics = list(tables)
    first = tables[metrics[0]]
    present = set(first.index.get_level_values(0))
    datasets = [d for d in config.DATASETS if d in present] + sorted(present - set(config.DATASETS))
    scenarios = list(first.columns)
    x = np.arange(len(scenarios))
    shown = [m for m in highlight if m in set(first.index.get_level_values(1))]
    fig, axes = plt.subplots(len(metrics), len(datasets), figsize=(6.2 * len(datasets), 3.4 * len(metrics)),
                             sharex=True, squeeze=False)
    for i, metric in enumerate(metrics):
        log = metric in log_metrics
        values = tables[metric]
        flat = values.to_numpy(dtype=float)
        floor = np.nanmin(flat[flat > 0]) / 2 if log else None
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            part = values.loc[dataset]
            for model in [m for m in part.index if m not in highlight]:
                y = part.loc[model].to_numpy(dtype=float)
                ax.plot(x, np.maximum(y, floor) if log else y, color="#c8c8c8", lw=1.2, zorder=1)
            ends = []
            for model in [m for m in shown if m in part.index]:
                y = part.loc[model].to_numpy(dtype=float)
                y = np.maximum(y, floor) if log else y
                ax.plot(x, y, color=MODEL_COLORS.get(model, TEXT_INK2), lw=2.2, marker="o", ms=6,
                        markeredgecolor="white", markeredgewidth=1, zorder=3)
                if np.isfinite(y[-1]):
                    ends.append((np.log10(y[-1]) if log else y[-1], MODEL_NAMES.get(model, model)))
            if log:                         # trục log trọn các bậc 10 chứa mọi giá trị của ô
                shown_values = np.maximum(part.to_numpy(dtype=float), floor)
                ax.set_yscale("log")
                ax.set_ylim(10 ** np.floor(np.log10(np.nanmin(shown_values))) / 1.3,
                            min(10 ** np.ceil(np.log10(np.nanmax(shown_values))), 1.0) * 1.3)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g}%".replace(".", ",")))
            else:
                ax.set_ylim(-0.02, 1.05)
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            low, high = np.log10(ax.get_ylim()) if log else ax.get_ylim()
            for v, name in _spread_centered(ends, gap=0.075 * (high - low), low=low, high=high):
                ax.annotate(name, (x[-1], 10 ** v if log else v), xytext=(10, 0), textcoords="offset points",
                            va="center", color=TEXT_INK, fontsize=9)
            ax.set_xticks(x, [(scenario_labels or {}).get(s, s) for s in scenarios])
            ax.set_xlim(-0.25, len(scenarios) - 1 + 0.9)
            ax.grid(axis="y", color=GRID_INK, alpha=1)
            ax.grid(axis="x", visible=False)
            ax.tick_params(which="both", colors=TEXT_INK2, length=0)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#c2c2c2")
            ax.set_title(f"{(dataset_names or {}).get(dataset, dataset)} · {metric}", loc="left", fontsize=10,
                         color=TEXT_INK)
    handles = [Line2D([], [], color=MODEL_COLORS.get(m, TEXT_INK2), lw=2.2, marker="o", ms=6,
                      markeredgecolor="white", label=MODEL_NAMES.get(m, m)) for m in shown]
    handles.append(Line2D([], [], color="#c8c8c8", lw=1.2, label="các mô hình khác"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return fig


def plot_auc_matrix(values, row_names: dict | None = None, network_names: dict | None = None,
                    row_label: str = "", inside_label: str = "cùng mạng"):
    """Ma trận ROC-AUC: hàng = nhóm cột hoặc mô hình, cột = (mạng train, mạng test).  (C8)

    values: DataFrame có cột là MultiIndex (train, test); các cột cùng mạng train đứng cạnh nhau. Màu chia hai phía
    quanh 0,5 (đoán ngẫu nhiên): xanh là còn tách đúng, cam là tách ngược. Cột có train trùng test ghi inside_label.
    Ô trống (NaN) để trắng. Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    names = network_names or {}
    cmap = LinearSegmentedColormap.from_list("auc", ["#a83c0c", "#efeeec", "#1757ac"])
    n_rows = len(values)
    x, left = [], 0.0
    for j, (train, _) in enumerate(values.columns):
        left += 0.25 if j and train != values.columns[j - 1][0] else 0.0      # khe hở giữa các mạng train
        x.append(left)
        left += 1.0
    fig, ax = plt.subplots(figsize=(1.9 + 0.98 * left, 1.35 + 0.42 * n_rows))
    for i in range(n_rows):
        for j, x0 in enumerate(x):
            v = float(values.iloc[i, j])
            if np.isnan(v):
                continue
            ax.add_patch(Rectangle((x0, i), 1, 1, facecolor=cmap(v), edgecolor="white", linewidth=2))
            linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in cmap(v)[:3]]
            dark = np.dot(linear, (0.2126, 0.7152, 0.0722)) < 0.18     # dưới mức này chữ trắng tương phản hơn chữ đen
            ax.text(x0 + 0.5, i + 0.5, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=10,
                    color="white" if dark else TEXT_INK)
    ax.set_xlim(0, left)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks([x0 + 0.5 for x0 in x], [inside_label if train == test else f"→ {names.get(test, test)}"
                                           for train, test in values.columns], fontsize=9)
    ax.set_yticks(np.arange(n_rows) + 0.5, [(row_names or {}).get(r, r) for r in values.index])
    for train in dict.fromkeys(values.columns.get_level_values(0)):
        span = [x0 for x0, (t, _) in zip(x, values.columns) if t == train]
        title = " + ".join(names.get(t, t) for t in train.split("+"))
        ax.text((span[0] + span[-1] + 1) / 2, -0.25, f"Train trên {title}", ha="center", va="bottom", fontsize=10,
                color=TEXT_INK)
    ax.set_ylabel(row_label, color=TEXT_INK2)
    ax.grid(visible=False)
    ax.tick_params(colors=TEXT_INK2, length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def plot_group_effect(effect, groups: list[str], row_names: dict | None = None, network_names: dict | None = None,
                      metric: str = "roc_auc", metric_name: str = "ROC-AUC"):
    """Bỏ từng nhóm cột thì kết quả trên mạng khác đổi bao nhiêu: mỗi nguồn train một ô.  (C8)

    effect: bảng của cross.group_effect. Mỗi hàng một nhóm trong groups; mỗi mạng test một dấu (màu và hình riêng) ở
    chênh lệch trung bình trên các tập con, đoạn thẳng là nhỏ nhất–lớn nhất. Bên phải vạch 0: bỏ nhóm thì tốt lên.
    Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    names = network_names or {}
    markers = {"unsw": "o", "cic2018": "s", "toniot": "D"}
    sources = list(dict.fromkeys(effect["source"]))
    y = np.arange(len(groups))[::-1].astype(float)
    fig, axes = plt.subplots(1, len(sources), figsize=(1.6 + 3.7 * len(sources), 1.5 + 0.55 * len(groups)),
                             sharex=True, sharey=True, squeeze=False)
    for ax, source in zip(axes[0], sources):
        part = effect[effect["source"] == source]
        tests = list(dict.fromkeys(part["test"]))
        ax.axvline(0, color=TEXT_INK2, lw=1, zorder=1)
        for k, test in enumerate(tests):
            rows = part[part["test"] == test].set_index("dropped").loc[groups]
            at = y - (k - (len(tests) - 1) / 2) * 0.3
            color = DATASET_COLORS.get(test, TEXT_INK2)
            ax.hlines(at, rows[f"{metric}_min"], rows[f"{metric}_max"], color=color, lw=2, zorder=2)
            ax.scatter(rows[f"{metric}_diff"], at, s=58, marker=markers.get(test, "o"), color=color, edgecolor="white",
                       linewidth=1.2, zorder=3)
        ax.set_title("Train trên " + " + ".join(names.get(t, t) for t in source.split("+")), loc="left", fontsize=10,
                     color=TEXT_INK)
        ax.set_xlabel(f"thay đổi {metric_name}", color=TEXT_INK2)
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:+.2g}".replace(".", ",").replace("-", "−") if abs(v) > 1e-9 else "0"))
        ax.grid(axis="x", color=GRID_INK, alpha=1)
        ax.grid(axis="y", visible=False)
        ax.tick_params(colors=TEXT_INK2, length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    axes[0, 0].set_yticks(y, [(row_names or {}).get(g, g) for g in groups])
    axes[0, 0].set_ylim(-0.6, len(groups) - 0.4)
    shown = [n for n in DATASET_COLORS if n in set(effect["test"])]
    handles = [Line2D([], [], color=DATASET_COLORS[n], lw=2, marker=markers.get(n, "o"), ms=7, markeredgecolor="white",
                      label=f"test trên {names.get(n, n)}") for n in shown]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return fig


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


def plot_learning_curve(table, metric: str = "macro_f1", metric_name: str = "macro-F1",
                        dataset_names: dict | None = None, reference_notes: dict | None = None,
                        xlabel: str = "số dòng train (thang log)"):
    """metric theo số dòng train, mỗi mô hình một đường; đường đứt là mô hình train trên toàn bộ train.  (A14)

    table: mỗi dòng một lần train với cột dataset, model, n_train, seed và metric, ví dụ
    results/metrics/a14_tabpfn-vs-xgb.csv. Dòng có seed trống là mốc (toàn bộ train): đường ngang nét đứt màu xám,
    nhãn ghi số dòng train, thêm reference_notes[bộ] nếu có (ví dụ tỉ lệ Benign). Các dòng còn lại: đường nối kết
    quả ở seed nhỏ nhất của mỗi cỡ (tập con dùng chung cho mọi mô hình); mô hình có nhiều seed ở một cỡ thì thêm
    dải nhạt từ nhỏ nhất đến lớn nhất. Mỗi bộ dữ liệu một ô, trục hoành theo thang log, tên mô hình ghi ở cuối
    đường. Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    datasets = [d for d in config.DATASETS if d in set(table["dataset"])] or sorted(set(table["dataset"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 3.8), squeeze=False)
    bands = {}
    for ax, dataset in zip(axes[0], datasets):
        part = table[table["dataset"] == dataset]
        subsets, full = part[part["seed"].notna()], part[part["seed"].isna()]
        models = [m for m in MODEL_COLORS if m in set(subsets["model"])]
        models += sorted(set(subsets["model"]) - set(models))
        ends = []
        for model in models:
            rows = subsets[subsets["model"] == model]
            color = MODEL_COLORS.get(model, TEXT_INK2)
            spread = rows.groupby("n_train")[metric].agg(["min", "max", "size"])
            if (spread["size"] > 1).any():
                ax.fill_between(spread.index, spread["min"], spread["max"], color=color, alpha=0.18, lw=0)
                bands[model] = int(spread["size"].max())
            line = rows.loc[rows.groupby("n_train")["seed"].idxmin()].sort_values("n_train")
            ax.plot(line["n_train"], line[metric], "-", color=color, lw=2, marker="o", ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            ends.append((line[metric].iloc[-1], MODEL_NAMES.get(model, model), line["n_train"].iloc[-1]))
        low, high = ax.get_ylim()
        for _, row in full.iterrows():
            ax.axhline(row[metric], color="#9a9a9a", lw=1.5, ls="--", zorder=1)
            count = f"{row['n_train']:,.0f}".replace(",", ".")
            note = (reference_notes or {}).get(dataset, "")
            ax.annotate(f"{MODEL_NAMES.get(row['model'], row['model'])}, toàn bộ train ({count} dòng{note})",
                        (0.01, row[metric]), xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", color=TEXT_INK2, fontsize=9)
            low, high = min(low, row[metric]), max(high, row[metric])
        for y, name, x in _spread(ends, gap=0.06 * (high - low)):
            ax.annotate(name, (x, y), xytext=(8, 0), textcoords="offset points", va="center", color=TEXT_INK,
                        fontsize=9)
        sizes = sorted(set(subsets["n_train"]))
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{n:,}".replace(",", ".") for n in sizes])
        ax.minorticks_off()
        ax.set_xlim(sizes[0] / 1.4, sizes[-1] * 2.2)
        ax.set_ylim(low - 0.05 * (high - low), high + 0.12 * (high - low))
        ax.grid(axis="y", color=GRID_INK, alpha=1)
        ax.grid(axis="x", visible=False)
        ax.tick_params(colors=TEXT_INK2, length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.set_title((dataset_names or {}).get(dataset, dataset), loc="left", fontsize=10, color=TEXT_INK)
        ax.set_xlabel(xlabel, color=TEXT_INK2)
        ax.set_ylabel(metric_name, color=TEXT_INK2)
    handles = [Patch(color=MODEL_COLORS.get(m, TEXT_INK2), alpha=0.18,
                     label=f"{MODEL_NAMES.get(m, m)}: thấp nhất – cao nhất trên {k} tập con khác nhau")
               for m, k in bands.items()]
    if handles:
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return fig


def plot_recapture(table, dataset_names: dict | None = None, detector_names: dict | None = None,
                   alpha: float | None = None):
    """Tỉ lệ bộ phát hiện bất thường báo động trên các flow đã né bộ phân loại, trước và sau khi bị sửa.  (B12)

    table: mỗi dòng một (dataset, detector) với cột n_evaded, alert_before_evaded (báo động trên flow gốc) và
    recapture_rate (báo động trên flow đã sửa, tức tỉ lệ bị bắt lại), ví dụ results/metrics/b12_recapture.csv đã lọc
    một threat và một ε. Mỗi bộ dữ liệu một ô, mỗi bộ phát hiện một hàng theo thứ tự dòng của table: chấm rỗng là
    trước, chấm đặc là sau, nhãn trên chấm đặc ghi tỉ lệ sau. alpha: đường đứt ở mức báo động giả danh nghĩa trên
    Benign.
    Trả về Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    datasets = [d for d in config.DATASETS if d in set(table["dataset"])] or sorted(set(table["dataset"]))
    detectors = list(dict.fromkeys(table["detector"]))
    after_color = COLORS["unknown"]          # flow bị bắt lại thành cảnh báo "chưa xác định" của hệ lai
    right = max(table["alert_before_evaded"].max(), table["recapture_rate"].max(), alpha or 0) * 1.2
    y = np.arange(len(detectors))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 0.5 * len(detectors) + 1.5),
                             sharey=True, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        part = table[table["dataset"] == dataset].set_index("detector").reindex(detectors)
        before, after = part["alert_before_evaded"].to_numpy(), part["recapture_rate"].to_numpy()
        ax.hlines(y, np.minimum(before, after), np.maximum(before, after), color="#c2c2c2", lw=2, zorder=1)
        ax.scatter(before, y, s=64, facecolor="white", edgecolor="#9a9a9a", linewidth=1.6, zorder=2)
        ax.scatter(after, y, s=64, color=after_color, edgecolor="white", linewidth=1, zorder=3)
        for a, position in zip(after, y):
            ax.annotate(f"{a:.1%}".replace(".", ","), (a, position), xytext=(0, 7), textcoords="offset points",
                        ha="center", va="bottom", color=TEXT_INK, fontsize=9)
        if alpha is not None:
            ax.axvline(alpha, color="#9a9a9a", lw=1, ls="--", zorder=0)
        n_evaded = f"{int(part['n_evaded'].max()):,}".replace(",", ".")
        ax.set_title(f"{(dataset_names or {}).get(dataset, dataset)} · {n_evaded} flow đã né bộ phân loại",
                     loc="left", fontsize=10, color=TEXT_INK)
        ax.set_yticks(y, [(detector_names or {}).get(d, d) for d in detectors])
        ax.set_ylim(len(detectors) - 0.5, -0.5)
        ax.set_xlim(0, right)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("tỉ lệ bị bộ phát hiện báo động", color=TEXT_INK2)
        ax.grid(axis="x", color=GRID_INK, alpha=1)
        ax.grid(axis="y", visible=False)
        ax.tick_params(colors=TEXT_INK2, length=0)
        ax.tick_params(axis="y", colors=TEXT_INK)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    handles = [Line2D([], [], ls="", marker="o", ms=8, mfc="white", mec="#9a9a9a", mew=1.6,
                      label="trước khi bị sửa"),
               Line2D([], [], ls="", marker="o", ms=8, color=after_color, mec="white",
                      label="sau khi bị sửa (bị bắt lại)")]
    if alpha is not None:
        handles.append(Line2D([], [], color="#9a9a9a", lw=1, ls="--",
                              label=f"α = {alpha:.0%}: tỉ lệ báo động trên Benign"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    return fig


def _spread_centered(points: list[tuple], gap: float, low: float = -np.inf, high: float = np.inf) -> list[tuple]:
    """Như _spread, nhưng mỗi cụm nhãn bị giãn được dời lại cho tâm cụm trùng tâm các điểm gốc của nó."""
    placed = _spread(points, gap, low, high)
    original = sorted(p[0] for p in points)
    ys = [p[0] for p in placed]
    start = 0
    for k in range(1, len(ys) + 1):
        if k == len(ys) or ys[k] - ys[k - 1] > gap + 1e-9:          # hết một cụm: [start, k)
            shift = np.mean(original[start:k]) - np.mean(ys[start:k])
            shift = min(max(shift, low - ys[start]), high - ys[k - 1])
            if start > 0:
                shift = max(shift, ys[start - 1] + gap - ys[start])
            ys[start:k] = [y + shift for y in ys[start:k]]
            start = k
    return [(y, *p[1:]) for y, p in zip(ys, placed)]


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
