"""Bước 4: bộ phát hiện bất thường (chỉ train trên Benign), conformal và hệ lai.  Phụ trách: B (B5, B7, B8, B11)

Cần chạy bước 3 trước: hệ lai đọc dự đoán của bộ phân loại BEST_CLASSIFIER.
Chạy: python scripts/04_run_anomaly_hybrid.py [--dataset unsw] [--detectors iforest lof]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, config, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import anomaly, hybrid  # noqa: E402

BEST_CLASSIFIER = "xgb"    # TODO (B7): chốt mô hình tốt nhất sau mốc M2
HYBRID_DETECTOR = "iforest"
ALPHA = 0.01               # FPR tối đa do bộ phát hiện bất thường thêm vào


def run(dataset: str, scenario: str, detector_name: str) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train, cal, test = parts["train"], parts["cal"], parts["test"]
    benign_train = train[train[config.LABEL_BIN] == 0]

    cols = preprocessing.feature_columns(benign_train)
    detector = anomaly.make_detector(detector_name)
    detector.fit(benign_train[cols])
    pvalues = conformal.conformal_pvalues(anomaly.anomaly_score(detector, cal[cols]),
                                          anomaly.anomaly_score(detector, test[cols]))

    # Bộ phát hiện bất thường đứng một mình: nhãn nhị phân
    is_alert = conformal.alert(pvalues, ALPHA).astype(int)
    tracking.save_preds(dataset, scenario, detector_name, test[config.ID_COL],
                        test[config.LABEL_BIN], is_alert, 1 - pvalues)
    metrics = evaluate.evaluate(test[config.LABEL_BIN], is_alert, 1 - pvalues)
    tracking.log_experiment("B", "B5", dataset, scenario, detector_name,
                            params={"alpha": ALPHA}, metrics=metrics)

    # Hệ lai: phân loại trước, bất thường sau
    if detector_name == HYBRID_DETECTOR:
        clf = tracking.load_preds(dataset, scenario, BEST_CLASSIFIER).set_index(config.ID_COL)
        clf = clf.loc[test[config.ID_COL]]
        binary = scenario == "S4"
        y_hybrid = hybrid.combine(clf["y_pred"].to_numpy(), pvalues, ALPHA,
                                  benign_label=0 if binary else config.BENIGN,
                                  unknown_label=1 if binary else config.UNKNOWN)
        tracking.save_preds(dataset, scenario, "hybrid", test[config.ID_COL], clf["y_true"], y_hybrid)
        metrics = evaluate.evaluate(clf["y_true"], y_hybrid)
        tracking.log_experiment("B", "B7", dataset, scenario, "hybrid",
                                params={"classifier": BEST_CLASSIFIER, "detector": detector_name, "alpha": ALPHA},
                                metrics=metrics)
    print(f"{dataset} {scenario} {detector_name}: xong")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--detectors", nargs="+", choices=anomaly.MODEL_NAMES, default=list(anomaly.MODEL_NAMES))
    args = parser.parse_args()
    config.ensure_dirs()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        for scenario in splits.available_scenarios(dataset):
            for detector_name in args.detectors:
                run(dataset, scenario, detector_name)


if __name__ == "__main__":
    main()
