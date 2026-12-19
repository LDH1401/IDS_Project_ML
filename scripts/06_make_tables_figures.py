"""Bước 6: tổng hợp bảng mô hình × kịch bản và biểu đồ sụt giảm S1 → S4.  Phụ trách: B (B15)

Đọc mọi file trong results/preds/, đánh giá lại bằng cùng một hàm (evaluate.evaluate), xuất:
    results/metrics/b15_all-results.csv   mọi thước đo của mọi file dự đoán, kể cả biến thể của A7, A8 (xgb-none, ...)
    results/metrics/b15_main-table.csv    macro-F1: hàng = (bộ, mô hình), cột = S1..S4
    results/metrics/b15_dr-fpr.csv        Detection Rate và FPR: hàng = (bộ, mô hình, thước đo), cột = S1..S4
    results/figures/b15_s1-s4-drop.png    Detection Rate và FPR theo kịch bản
Hai bảng chính và hình chỉ gồm MAIN_MODELS: 7 bộ phân loại (cấu hình mặc định, A7), 4 bộ phát hiện bất thường và hệ lai.
S3 lấy trung bình các họ bị giấu; S4 của một bộ là train trên bộ đó, test trên bộ kia. Nhãn đánh giá theo file dự đoán:
bộ phân loại và hệ lai dùng họ tấn công ở S1–S3 (cảnh báo "chưa xác định" của hệ lai tính là sai nhãn trong macro-F1,
nhưng tính là phát hiện trong Detection Rate), nhị phân ở S4; bộ phát hiện bất thường luôn nhị phân.
Chạy: python scripts/06_make_tables_figures.py (make report). Khoảng 3 phút cho 200 file dự đoán.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, evaluate, plots, tracking  # noqa: E402
from src.models import anomaly, classifiers  # noqa: E402

MAIN_MODELS = (*classifiers.MODEL_NAMES, *anomaly.MODEL_NAMES, "hybrid")
DATASET_NAMES = {"unsw": "NF-UNSW-NB15-v2", "cic2018": "NF-CSE-CIC-IDS2018-v2"}
SCENARIO_LABELS = {"S1": "S1\nngẫu nhiên", "S2": "S2\nbỏ trùng lặp", "S3": "S3\nzero-day", "S4": "S4\nsang bộ kia"}


def by_scenario(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Hàng = (dataset, model) theo thứ tự config.DATASETS × MAIN_MODELS, cột = S1..S4; S3 trung bình các họ."""
    wide = (table.groupby(["dataset", "model", "scenario_group"])[metric].mean()
            .unstack("scenario_group").reindex(columns=list(plots.SCENARIO_ORDER)))
    order = [(d, m) for d in config.DATASETS for m in MAIN_MODELS if (d, m) in wide.index]
    return wide.reindex(pd.MultiIndex.from_tuples(order, names=["dataset", "model"]))


def main() -> None:
    config.ensure_dirs()
    start = time.time()
    rows = []
    for path in sorted(config.PREDS_DIR.glob("*.parquet")):
        info = tracking.parse_pred_name(path)
        preds = pd.read_parquet(path)
        metrics = evaluate.evaluate(preds["y_true"], preds["y_pred"], preds.get("score"))
        rows.append({**info, **{k: v for k, v in metrics.items() if not isinstance(v, dict)}})
    if not rows:
        raise SystemExit(f"Chưa có file dự đoán nào trong {config.PREDS_DIR}. Chạy bước 3, 4 trước.")

    table = pd.DataFrame(rows)
    table.to_csv(config.METRICS_DIR / "b15_all-results.csv", index=False)

    table = table[table["model"].isin(MAIN_MODELS)].assign(scenario_group=lambda t: t["scenario"].str.split("-").str[0])
    main_table = by_scenario(table, "macro_f1")
    main_table.to_csv(config.METRICS_DIR / "b15_main-table.csv")
    print("macro-F1:\n", main_table.round(3), sep="")

    rates = {"Detection Rate": by_scenario(table, "detection_rate"), "FPR": by_scenario(table, "fpr")}
    dr_fpr = pd.concat({"detection_rate": rates["Detection Rate"], "fpr": rates["FPR"]}, names=["metric"])
    dr_fpr = dr_fpr.reorder_levels(["dataset", "model", "metric"])
    dr_fpr.loc[[(*key, m) for key in main_table.index for m in ("detection_rate", "fpr")]] \
        .to_csv(config.METRICS_DIR / "b15_dr-fpr.csv")

    plots.setup_style()
    fig = plots.plot_scenario_drop(rates, DATASET_NAMES, SCENARIO_LABELS, log_metrics=("FPR",))
    print("Đã lưu", plots.save_fig(fig, "b15_s1-s4-drop"))
    print(f"{len(rows)} file dự đoán, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
