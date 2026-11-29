"""Bước 3: train bộ phân loại trên mọi kịch bản, lưu dự đoán và nhật ký.  Phụ trách: A (A6–A8)

Chạy: python scripts/03_run_classifiers.py [--dataset unsw] [--models xgb rf]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

# SVM (RBF) và KNN không chạy nổi trên hàng triệu dòng: giới hạn số dòng train (kế hoạch mục 8.3)
MAX_TRAIN_ROWS = {"svm": 50_000, "knn": 100_000}


def target_col(scenario: str) -> str:
    """S4 so sánh hai mạng khác nhau nên dùng nhãn nhị phân; các kịch bản khác dùng họ tấn công."""
    return config.LABEL_BIN if scenario == "S4" else config.LABEL_FAMILY


def run(dataset: str, scenario: str, model_name: str) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train, test = parts["train"], parts["test"]
    if model_name in MAX_TRAIN_ROWS and len(train) > MAX_TRAIN_ROWS[model_name]:
        # TODO (A6): lấy mẫu phân tầng thay cho lấy mẫu ngẫu nhiên đơn giản
        train = train.sample(MAX_TRAIN_ROWS[model_name], random_state=config.RANDOM_STATE)

    y = target_col(scenario)
    cols = preprocessing.feature_columns(train)
    model = classifiers.make_classifier(model_name)
    model.fit(train[cols], train[y])

    y_pred = model.predict(test[cols])
    score = classifiers.attack_score(model, test[cols])
    tracking.save_preds(dataset, scenario, model_name, test[config.ID_COL], test[y], y_pred, score)

    metrics = evaluate.evaluate(test[y], y_pred, score)
    tracking.log_experiment("A", "A6", dataset, scenario, model_name, metrics=metrics)
    print(f"{dataset} {scenario} {model_name}: macro-F1 = {metrics.get('macro_f1')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--models", nargs="+", choices=classifiers.MODEL_NAMES, default=list(classifiers.MODEL_NAMES))
    args = parser.parse_args()
    config.ensure_dirs()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        for scenario in splits.available_scenarios(dataset):
            for model_name in args.models:
                run(dataset, scenario, model_name)


if __name__ == "__main__":
    main()
