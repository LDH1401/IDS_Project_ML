"""Bước 3: train bộ phân loại trên các kịch bản, lưu dự đoán và nhật ký.  Phụ trách: A (A6–A8)

Chạy: python scripts/03_run_classifiers.py [--dataset unsw] [--scenarios S1 S2] [--models xgb rf]
      --scenarios nhận tên đầy đủ (S3-dos) hoặc tiền tố (S3 = mọi S3-<họ>); mặc định: mọi kịch bản có file chia.
      Qua make: make classify SCENARIOS="S1 S2"
Mỗi (bộ, kịch bản, mô hình): dự đoán trên test vào results/preds/, một dòng nhật ký vào
results/logs/experiments_A.csv (chạy lại thì thêm dòng mới; khi đọc lấy dòng mới nhất).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

IMBALANCE = "class_weight"      # A7 so sánh các cách khác
# SVM và KNN không chạy nổi trên hàng triệu dòng: giới hạn số dòng train (kế hoạch mục 8.3).
# Lấy mẫu phân tầng theo họ tấn công (data.sample_stratified): họ có không quá SUBSAMPLE_MIN_PER_CLASS dòng
# giữ hết, họ lớn hơn được ít nhất chừng ấy dòng, phần còn lại chia theo tỉ lệ số dòng.
MAX_TRAIN_ROWS = {"svm": 50_000, "knn": 100_000}
SUBSAMPLE_MIN_PER_CLASS = 1_000


def target_col(scenario: str) -> str:
    """S4 so sánh hai mạng khác nhau nên dùng nhãn nhị phân; các kịch bản khác dùng họ tấn công."""
    return config.LABEL_BIN if scenario == "S4" else config.LABEL_FAMILY


def select_scenarios(available: list[str], wanted: list[str] | None) -> list[str]:
    """Lọc kịch bản theo tên đầy đủ hoặc tiền tố: "S3" khớp mọi "S3-<họ>". wanted rỗng: giữ tất cả."""
    if not wanted:
        return list(available)
    return [s for s in available if any(s == w or s.startswith(f"{w}-") for w in wanted)]


def training_rows(train, model_name: str):
    """Tập train của mô hình: toàn bộ, hoặc mẫu phân tầng nếu mô hình bị giới hạn số dòng."""
    limit = MAX_TRAIN_ROWS.get(model_name)
    if limit is None or len(train) <= limit:
        return train
    return data.sample_stratified(train, limit, by=config.LABEL_FAMILY, min_per_class=SUBSAMPLE_MIN_PER_CLASS)


def run(dataset: str, scenario: str, model_names: list[str]) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train, test = parts["train"], parts["test"]
    del parts                                     # tập cal không dùng ở bước này
    y = target_col(scenario)
    cols = preprocessing.feature_columns(train)
    for model_name in model_names:
        fit_on = training_rows(train, model_name)
        model = classifiers.make_classifier(model_name, imbalance=IMBALANCE)
        start = time.perf_counter()
        model.fit(fit_on[cols], fit_on[y])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred, score = classifiers.predict_with_score(model, test[cols])
        predict_seconds = time.perf_counter() - start

        tracking.save_preds(dataset, scenario, model_name, test[config.ID_COL], test[y], y_pred, score)
        metrics = evaluate.evaluate(test[y], y_pred, score)
        metrics.update(fit_seconds=round(fit_seconds, 1), predict_seconds=round(predict_seconds, 1))
        params = {"imbalance": IMBALANCE, "n_train": len(fit_on), "n_train_full": len(train)}
        tracking.log_experiment("A", "A6", dataset, scenario, model_name, params=params, metrics=metrics)
        print(f"{dataset} {scenario} {model_name}: macro-F1 = {metrics['macro_f1']:.4f}, "
              f"fit {fit_seconds:.0f} s, predict {predict_seconds:.0f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", metavar="KỊCH_BẢN",
                        help="ví dụ S1 S2, hoặc S3 cho mọi S3-<họ>; mặc định: mọi kịch bản có file chia")
    parser.add_argument("--models", nargs="+", choices=classifiers.MODEL_NAMES, default=list(classifiers.MODEL_NAMES))
    args = parser.parse_args()
    datasets = config.DATASETS if args.dataset == "all" else [args.dataset]
    plan = {ds: select_scenarios(splits.available_scenarios(ds), args.scenarios) for ds in datasets}
    if not any(plan.values()):
        parser.error(f"không có kịch bản nào khớp {args.scenarios}; các file chia nằm ở {config.SPLITS_DIR}")
    config.ensure_dirs()
    for dataset, scenarios in plan.items():
        for scenario in scenarios:
            run(dataset, scenario, args.models)


if __name__ == "__main__":
    main()
