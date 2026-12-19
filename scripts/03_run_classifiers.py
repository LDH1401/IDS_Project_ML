"""Bước 3: train bộ phân loại trên các kịch bản, lưu dự đoán và nhật ký.  Phụ trách: A (A6–A8)

Chạy: python scripts/03_run_classifiers.py [--dataset unsw] [--scenarios S1 S2] [--models xgb rf]
      --scenarios nhận tên đầy đủ (S3-dos) hoặc tiền tố (S3 = mọi S3-<họ>); mặc định: mọi kịch bản có file chia.
      Qua make: make classify SCENARIOS="S1 S2"
Mỗi (bộ, kịch bản, mô hình): dự đoán trên test vào results/preds/, một dòng nhật ký vào
results/logs/experiments_A.csv (chạy lại thì thêm dòng mới; khi đọc lấy dòng mới nhất).

So sánh cách xử lý mất cân bằng (A7): thêm --imbalance none class_weight undersample smote.
      Nhật ký ghi task A7; dự đoán lưu tên <mô hình>-<cách> (ví dụ unsw_S2_xgb-smote.parquet, class_weight
      thành class-weight) nên không ghi đè dự đoán của cấu hình mặc định IMBALANCE, thứ hệ lai (B7) đọc.
      knn với class_weight bị bỏ qua: KNN không có trọng số lớp nên giống hệt none.
      Qua make: make imbalance  (kịch bản S2)
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

# Cách xử lý mất cân bằng mặc định: không xử lý ("none"). A6 chạy S1, S2 lần đầu với "class_weight"; A7 so sánh
# bốn cách ở S2, chọn "none" (A02 mục 3, ý 5 của mục 5) rồi chạy lại S1, S2.
IMBALANCE = classifiers.DEFAULT_IMBALANCE
SAMPLING_STRATEGY = {"undersample": classifiers.undersample_strategy, "smote": classifiers.smote_strategy}
# SVM và KNN không chạy nổi trên hàng triệu dòng: chỉ train trên mẫu phân tầng (classifiers.training_rows,
# giới hạn classifiers.MAX_TRAIN_ROWS; kế hoạch mục 8.3).


def select_scenarios(available: list[str], wanted: list[str] | None) -> list[str]:
    """Lọc kịch bản theo tên đầy đủ hoặc tiền tố: "S3" khớp mọi "S3-<họ>". wanted rỗng: giữ tất cả."""
    if not wanted:
        return list(available)
    return [s for s in available if any(s == w or s.startswith(f"{w}-") for w in wanted)]


def rows_after_sampling(y, imbalance: str) -> int:
    """Số dòng mô hình nhận lúc fit sau bước lấy mẫu (undersample bỏ bớt Benign, smote sinh thêm dòng)."""
    strategy = SAMPLING_STRATEGY.get(imbalance)
    if strategy is None:
        return len(y)
    counts = pd.Series(y).value_counts()
    return int(len(y) + sum(n - counts[label] for label, n in strategy(y).items()))


def run(dataset: str, scenario: str, model_names: list[str], imbalances: list[str] | None = None) -> None:
    """imbalances=None: cấu hình mặc định IMBALANCE (task A6). Có danh sách: so sánh các cách (task A7)."""
    compare = imbalances is not None
    parts = splits.load_scenario(dataset, scenario)
    train, test = parts["train"], parts["test"]
    del parts                                     # tập cal không dùng ở bước này
    y = classifiers.target_col(scenario)
    cols = preprocessing.feature_columns(train)
    for model_name in model_names:
        fit_on = classifiers.training_rows(train, model_name)
        for imbalance in imbalances or [IMBALANCE]:
            if compare and model_name == "knn" and imbalance == "class_weight":
                print(f"{dataset} {scenario} knn class_weight: bỏ qua, giống hệt none", flush=True)
                continue
            model = classifiers.make_classifier(model_name, imbalance=imbalance)
            start = time.perf_counter()
            model.fit(fit_on[cols], fit_on[y])
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            y_pred, score = classifiers.predict_with_score(model, test[cols])
            predict_seconds = time.perf_counter() - start

            pred_name = f"{model_name}-{imbalance.replace('_', '-')}" if compare else model_name
            tracking.save_preds(dataset, scenario, pred_name, test[config.ID_COL], test[y], y_pred, score)
            metrics = evaluate.evaluate(test[y], y_pred, score)
            metrics.update(fit_seconds=round(fit_seconds, 1), predict_seconds=round(predict_seconds, 1))
            params = {"imbalance": imbalance, "n_train": len(fit_on), "n_train_full": len(train)}
            if imbalance in SAMPLING_STRATEGY:
                params["n_after_sampling"] = rows_after_sampling(fit_on[y], imbalance)
            tracking.log_experiment("A", "A7" if compare else "A6", dataset, scenario, model_name,
                                    params=params, metrics=metrics)
            print(f"{dataset} {scenario} {model_name} {imbalance}: macro-F1 = {metrics['macro_f1']:.4f}, "
                  f"fit {fit_seconds:.0f} s, predict {predict_seconds:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", metavar="KỊCH_BẢN",
                        help="ví dụ S1 S2, hoặc S3 cho mọi S3-<họ>; mặc định: mọi kịch bản có file chia")
    parser.add_argument("--models", nargs="+", choices=classifiers.MODEL_NAMES, default=list(classifiers.MODEL_NAMES))
    parser.add_argument("--imbalance", nargs="+", choices=classifiers.IMBALANCE_OPTIONS, metavar="CÁCH",
                        help=f"so sánh các cách xử lý mất cân bằng (A7), chọn trong {classifiers.IMBALANCE_OPTIONS}; "
                             f"bỏ trống: chỉ chạy cấu hình mặc định {IMBALANCE!r}")
    args = parser.parse_args()
    datasets = config.DATASETS if args.dataset == "all" else [args.dataset]
    plan = {ds: select_scenarios(splits.available_scenarios(ds), args.scenarios) for ds in datasets}
    if not any(plan.values()):
        parser.error(f"không có kịch bản nào khớp {args.scenarios}; các file chia nằm ở {config.SPLITS_DIR}")
    config.ensure_dirs()
    for dataset, scenarios in plan.items():
        for scenario in scenarios:
            run(dataset, scenario, args.models, args.imbalance)


if __name__ == "__main__":
    main()
