"""Bước 3 (A10): thí nghiệm loại bỏ shortcut, train lại XGBoost sau khi bỏ từng nhóm cột.  Phụ trách: A

Chạy: python scripts/03_shortcut_ablation.py [--dataset unsw] [--scenarios S4 S2 S1] [--groups ttl window]
                                              [--repeats 5]
      Qua make: make ablation
Mỗi (bộ, kịch bản), explain.shortcut_ablation train lại XGBoost (cấu hình mặc định như make classify; nhãn họ
tấn công, riêng S4 nhãn nhị phân) theo từng cách bỏ cột: đủ cột (mốc), bỏ từng nhóm trong features.yaml →
shortcut_candidates, và bỏ mọi nhóm cùng lúc. Mỗi (cách bỏ, lần train) một dòng nhật ký task A10
(params.dropped là tên cách bỏ, params.repeat là lần train), gồm các thước đo trên tập test và, ở lần train trên
toàn bộ train (repeat 0), tỉ lệ độ quan trọng SHAP của từng cột trên SHAP_ROWS dòng test.

Kịch bản: S1 theo kế hoạch; S2 là kết quả trong cùng mạng khi không còn bản trùng lặp (S1 bị bản trùng làm đẹp,
A02 ý 4); S4 là kết quả trên mạng kia. Mặc định chạy S4, S2 trước (nhanh), S1 sau cùng.
Lặp lại (REPEATS): kết quả S4 đổi nhiều khi dữ liệu train đổi một chút, nên ở S4 mỗi cách bỏ được train thêm
trên REPEATS[S4] tập con ngẫu nhiên FRAC của tập train (chung cho mọi cách bỏ) để biết thay đổi nào lớn hơn dao
động. --repeats N dùng N cho mọi kịch bản được chạy.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, explain, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIOS = ("S4", "S2", "S1")
MODEL = "xgb"                   # tốt nhất ở S1, S2 cả hai bộ (A02 mục 1); A9 giải thích mô hình này
SHAP_ROWS = 2_000               # số dòng test (lấy mẫu phân tầng theo họ) để tính tỉ lệ độ quan trọng
REPEATS = {"S4": 5}             # số lần train thêm trên tập con, theo kịch bản (không có: 0)
FRAC = 0.9                      # tỉ lệ tập con


def run(dataset: str, scenario: str, groups: list[str] | None, repeats: int) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train, test = parts["train"], parts["test"]
    del parts                                   # tập cal không dùng ở bước này
    target = classifiers.target_col(scenario)
    start = time.perf_counter()

    def log(row: dict) -> None:
        params = {"dropped": row["dropped"], "repeat": row["repeat"], "excluded": row["excluded"],
                  "n_features": row["n_features"], "imbalance": classifiers.DEFAULT_IMBALANCE, "target": target,
                  "n_train": row["n_train"], "train_frac": 1.0 if row["repeat"] == 0 else FRAC,
                  "n_shap": SHAP_ROWS if row["repeat"] == 0 else 0}
        metrics = {k: v for k, v in row.items() if k not in (*params, "test")}
        tracking.log_experiment("A", "A10", dataset, scenario, MODEL, params=params, metrics=metrics)
        print(f"{dataset} {scenario} bỏ {row['dropped']:<8} lần {row['repeat']} ({row['n_features']} cột): "
              f"macro-F1 {row['macro_f1']:.4f}, DR {row['detection_rate']:.4f}, FPR {row['fpr']:.4f}, "
              f"PR-AUC {row['pr_auc']:.4f}; fit {row['fit_seconds']:.0f} s; "
              f"{(time.perf_counter() - start) / 60:.0f} phút", flush=True)

    explain.shortcut_ablation(train, {scenario: test}, target=target, groups=groups, model_name=MODEL,
                              shap_rows=SHAP_ROWS, repeats=repeats, frac=FRAC, callback=log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--groups", nargs="+", metavar="NHÓM",
                        help="nhóm trong features.yaml → shortcut_candidates; mặc định: mọi nhóm")
    parser.add_argument("--repeats", type=int, metavar="N",
                        help=f"số lần train thêm trên tập con {FRAC:.0%} của train; mặc định: {REPEATS}")
    args = parser.parse_args()
    config.ensure_dirs()
    datasets = config.DATASETS if args.dataset == "all" else [args.dataset]
    for scenario in args.scenarios:
        for dataset in datasets:
            repeats = REPEATS.get(scenario, 0) if args.repeats is None else args.repeats
            run(dataset, scenario, args.groups, repeats)


if __name__ == "__main__":
    main()
