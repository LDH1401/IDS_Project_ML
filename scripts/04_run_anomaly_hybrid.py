"""Bước 4: bộ phát hiện bất thường (chỉ train trên Benign), conformal và hệ lai.  Phụ trách: B (B5, B7, B8, B11)

Cần chạy bước 3 trước khi ghép hệ lai: hệ lai đọc dự đoán của bộ phân loại BEST_CLASSIFIER.
Chạy: python scripts/04_run_anomaly_hybrid.py [--dataset unsw] [--scenarios S1 S2] [--detectors iforest lof] [--skip-hybrid]
"""
import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, config, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import anomaly, hybrid  # noqa: E402

BEST_CLASSIFIER = "xgb"
HYBRID_DETECTOR = "iforest"
ALPHA = 0.01               # FPR tối đa do bộ phát hiện bất thường thêm vào


def run(dataset: str, scenario: str, detector_name: str,
        skip_hybrid: bool = False, hybrid_only: bool = False) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train = parts.pop("train")
    benign_train = train[train[config.LABEL_BIN] == 0]
    cal, test = parts["cal"], parts["test"]
    del parts, train                    # chỉ giữ Benign của train: bớt vài trăm MB RAM khi fit (S1 của UNSW)
    det_path = tracking.pred_path(dataset, scenario, detector_name)

    if hybrid_only and det_path.exists():
        saved = tracking.load_preds(dataset, scenario, detector_name).set_index(config.ID_COL)
        saved = saved.loc[test[config.ID_COL]]
        pvalues = 1.0 - saved["score"].to_numpy()
        metrics = evaluate.evaluate(test[config.LABEL_BIN], saved["y_pred"], saved["score"])
    else:
        cols = preprocessing.feature_columns(benign_train)
        detector = anomaly.make_detector(detector_name)
        detector.fit(benign_train[cols])
        pvalues = conformal.conformal_pvalues(
            anomaly.anomaly_score(detector, cal[cols]),
            anomaly.anomaly_score(detector, test[cols]),
        )
        # Bộ phát hiện bất thường đứng một mình: nhãn nhị phân
        is_alert = conformal.alert(pvalues, ALPHA).astype(int)
        tracking.save_preds(
            dataset, scenario, detector_name, test[config.ID_COL],
            test[config.LABEL_BIN], is_alert, 1 - pvalues,
        )
        metrics = evaluate.evaluate(test[config.LABEL_BIN], is_alert, 1 - pvalues)
        tracking.log_experiment(
            "B", "B5", dataset, scenario, detector_name,
            params={"alpha": ALPHA}, metrics=metrics,
        )
        del detector

    # Hệ lai: phân loại trước, bất thường sau
    if detector_name == HYBRID_DETECTOR and not skip_hybrid:
        clf_path = tracking.pred_path(dataset, scenario, BEST_CLASSIFIER)
        if not clf_path.exists():
            print(f"{dataset} {scenario}: bỏ qua hệ lai vì chưa có dự đoán {BEST_CLASSIFIER} (A6)")
        else:
            clf = tracking.load_preds(dataset, scenario, BEST_CLASSIFIER).set_index(config.ID_COL)
            clf = clf.loc[test[config.ID_COL]]
            binary = scenario == "S4"
            y_hybrid = hybrid.combine(
                clf["y_pred"].to_numpy(), pvalues, ALPHA,
                benign_label=0 if binary else config.BENIGN,
                unknown_label=1 if binary else config.UNKNOWN,
            )
            tracking.save_preds(dataset, scenario, "hybrid", test[config.ID_COL], clf["y_true"], y_hybrid)
            metrics = evaluate.evaluate(clf["y_true"], y_hybrid)
            tracking.log_experiment(
                "B", "B7", dataset, scenario, "hybrid",
                params={"classifier": BEST_CLASSIFIER, "detector": detector_name, "alpha": ALPHA},
                metrics=metrics,
            )

    print(f"{dataset} {scenario} {detector_name}: DR={metrics['detection_rate']:.4f}, FPR={metrics['fpr']:.4f}",
          flush=True)
    del benign_train, cal, test, pvalues
    gc.collect()


def select_scenarios(available: list[str], wanted: list[str] | None) -> list[str]:
    """Lọc kịch bản theo tên đầy đủ hoặc tiền tố: "S3" khớp mọi "S3-<họ>". wanted rỗng: giữ tất cả."""
    if not wanted:
        return list(available)
    return [s for s in available if any(s == w or s.startswith(f"{w}-") for w in wanted)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", default=None, help="ví dụ S1 S2, hoặc S3 cho mọi S3-<họ> (mặc định: tất cả)")
    parser.add_argument("--detectors", nargs="+", choices=anomaly.MODEL_NAMES, default=list(anomaly.MODEL_NAMES))
    parser.add_argument("--skip-hybrid", action="store_true", help="Chỉ chạy bộ phát hiện bất thường (B5)")
    parser.add_argument("--hybrid-only", action="store_true", help="Tái sử dụng điểm detector đã lưu (nếu có) để chạy nhanh hệ lai (B7)")
    args = parser.parse_args()
    datasets = config.DATASETS if args.dataset == "all" else [args.dataset]
    plan = {ds: select_scenarios(splits.available_scenarios(ds), args.scenarios) for ds in datasets}
    if not any(plan.values()):
        parser.error(f"không có kịch bản nào khớp {args.scenarios}")
    config.ensure_dirs()
    for dataset, scenarios in plan.items():
        for scenario in scenarios:
            for detector_name in args.detectors:
                run(dataset, scenario, detector_name, skip_hybrid=args.skip_hybrid, hybrid_only=args.hybrid_only)


if __name__ == "__main__":
    main()
