"""Bước 6: tổng hợp bảng mô hình × kịch bản và biểu đồ sụt giảm S1 → S4.  Phụ trách: B (B15)

Đọc mọi file trong results/preds/, đánh giá lại bằng cùng một hàm, xuất:
    results/metrics/b15_all-results.csv   mọi thước đo của mọi file dự đoán
    results/metrics/b15_main-table.csv    macro-F1: hàng = (bộ, mô hình), cột = S1..S4 (S3 lấy trung bình các họ)
    results/figures/b15_s1-s4-drop.png    biểu đồ sụt giảm
Chạy: python scripts/06_make_tables_figures.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, evaluate, plots, tracking  # noqa: E402


def main() -> None:
    config.ensure_dirs()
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

    table["scenario_group"] = table["scenario"].str.split("-").str[0]
    main_table = (table.groupby(["dataset", "model", "scenario_group"])["macro_f1"].mean()
                  .unstack("scenario_group").reindex(columns=list(plots.SCENARIO_ORDER)))
    main_table.to_csv(config.METRICS_DIR / "b15_main-table.csv")
    print(main_table.round(3))

    plots.setup_style()
    fig = plots.plot_scenario_drop(main_table)
    print("Đã lưu", plots.save_fig(fig, "b15_s1-s4-drop"))


if __name__ == "__main__":
    main()
