"""Bước 4 (B14, tuỳ chọn): so sánh Autoencoder (PyTorch) với Isolation Forest xuyên suốt S1 → S4.

Chạy: python scripts/04_run_autoencoder.py [--dataset all] [--scenarios S1 S2 S3 S4] [--alpha 0.01] [--epochs 200]
      Qua make: make autoencoder

Cần chạy trước: make classify (dự đoán xgb ở S2, S3-* cho phần hệ lai). Như hệ lai B7 (04_run_anomaly_hybrid.py),
tầng 2 dùng dự đoán XGBoost đã lưu chứ không train lại, nên xgb_only và hybrid_iforest trùng số B7, B8 trên mọi máy;
hybrid_iforest được so với dự đoán hệ lai đã lưu của B7 khi --alpha 0.01 (in số dòng khác nhau, phải bằng 0).
Thời gian trên máy 4 luồng CPU: khoảng 16 phút cho hai bộ (early stopping dừng ở epoch 38–141), RAM đỉnh khoảng 4 GB.

Quy ước cô lập:
- Không sửa MODEL_NAMES, không ghi vào results/logs/experiments_A.csv, không ghi đè results/preds/.
- Chỉ ghi nhật ký phần Autoencoder / hybrid-ae vào results/logs/experiments_B.csv với task="B14".
- Xuất 5 bảng CSV vào results/metrics/:
    b14_ae-vs-iforest.csv         so sánh DR, FPR, PR-AUC, FPR@DR95, Macro-F1, DR_zeroday, thời gian S1–S4
    b14_alert-rate-by-family.csv  tỉ lệ cảnh báo theo từng họ tấn công ở S2
    b14_hybrid-ae-vs-iforest.csv  xgb_only vs hybrid_iforest vs hybrid_autoencoder ở S2 và S3-*
    b14_conformal-sweep.csv       quét α ∈ {0.005, 0.01, 0.02, 0.05, 0.10} ở S2 và S4
    b14_loss-curves.csv           đường cong MSE train/val theo epoch ở S2
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, config, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import anomaly, classifiers, hybrid  # noqa: E402

ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.10)
DETECTORS = ("iforest", "autoencoder")
MAX_EPOCHS = 200              # đủ cao để early stopping tự dừng; với 20 epoch, epoch tốt nhất luôn là 19–20
CLASSIFIER = "xgb"            # tầng 2 của hệ lai, như BEST_CLASSIFIER của 04_run_anomaly_hybrid.py (B7)
B7_ALPHA = 0.01               # α của hệ lai đã lưu (ALPHA trong 04_run_anomaly_hybrid.py); chỉ so khi --alpha trùng


def _saved_pred(dataset: str, scenario: str, model: str, test: pd.DataFrame) -> np.ndarray:
    """Nhãn dự đoán đã lưu (results/preds) của một mô hình, xếp theo đúng thứ tự dòng của test."""
    saved = tracking.load_preds(dataset, scenario, model).set_index(config.ID_COL)
    return saved.loc[test[config.ID_COL], "y_pred"].to_numpy(dtype=object)


def select_scenarios(available: list[str], wanted: list[str] | None) -> list[str]:
    if not wanted:
        return list(available)
    return [s for s in available if any(s == w or s.startswith(f"{w}-") for w in wanted)]


def run_all(datasets: list[str], wanted_scenarios: list[str] | None, alpha: float, epochs: int) -> None:
    config.ensure_dirs()
    cmp_rows: list[dict] = []
    fam_rows: list[dict] = []
    hyb_rows: list[dict] = []
    conf_rows: list[dict] = []
    loss_rows: list[dict] = []

    for ds in datasets:
        scenarios = select_scenarios(splits.available_scenarios(ds), wanted_scenarios)
        for sc in scenarios:
            print(f"\n=== [{ds} · {sc}] ===", flush=True)
            parts = splits.load_scenario(ds, sc)
            train, cal, test = parts["train"], parts["cal"], parts["test"]
            del parts
            benign_train = train[train[config.LABEL_BIN] == 0]
            del train                   # chỉ cần Benign của train: XGBoost lấy từ dự đoán đã lưu
            cols = preprocessing.feature_columns(benign_train)
            y_bin = test[config.LABEL_BIN].to_numpy()
            y_fam = test[config.LABEL_FAMILY].astype(str).to_numpy()
            zd_family = sc.removeprefix("S3-") if sc.startswith("S3-") else None
            zd_mask = (y_fam == zd_family) if zd_family is not None else None

            pvals_by_det: dict[str, np.ndarray] = {}
            for det_name in DETECTORS:
                det = anomaly.make_detector(det_name, seed=config.RANDOM_STATE)
                if det_name == "autoencoder":
                    det[-1].set_params(epochs=epochs)

                t0 = time.perf_counter()
                det.fit(benign_train[cols])
                fit_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                cal_scores = anomaly.anomaly_score(det, cal[cols])
                test_scores = anomaly.anomaly_score(det, test[cols])
                pred_s = time.perf_counter() - t1

                pvals = conformal.conformal_pvalues(cal_scores, test_scores)
                pvals_by_det[det_name] = pvals
                alerts = conformal.alert(pvals, alpha).astype(int)
                metrics = evaluate.evaluate(y_bin, alerts, 1.0 - pvals)
                zd_dr = float(alerts[zd_mask].mean()) if zd_mask is not None else np.nan
                best_ep = int(det[-1].best_epoch_) if det_name == "autoencoder" else np.nan

                cmp_rows.append({
                    "dataset": ds,
                    "scenario": sc,
                    "detector": det_name,
                    "alpha": alpha,
                    "n_train_benign": len(benign_train),
                    "n_cal": len(cal),
                    "n_test": len(test),
                    "detection_rate": metrics["detection_rate"],
                    "fpr": metrics["fpr"],
                    "pr_auc": metrics["pr_auc"],
                    "fpr_at_dr95": metrics["fpr_at_dr95"],
                    "macro_f1": metrics["macro_f1"],
                    "dr_zeroday": zd_dr,
                    "fit_seconds": fit_s,
                    "predict_seconds": pred_s,
                    "best_epoch": best_ep,
                })
                print(
                    f"  {det_name:11s}: DR={metrics['detection_rate']:.4f}, FPR={metrics['fpr']:.4f}, "
                    f"PR-AUC={metrics['pr_auc']:.4f}, fit={fit_s:.1f}s, pred={pred_s:.1f}s"
                    + (f", DR_zd={zd_dr:.4f}" if zd_mask is not None else "")
                    + (f", best_ep={best_ep}" if det_name == "autoencoder" else ""),
                    flush=True,
                )

                if det_name == "autoencoder":
                    tracking.log_experiment(
                        "B", "B14", ds, sc, "autoencoder",
                        params={"alpha": alpha, "epochs": epochs, "best_epoch": best_ep,
                                "hidden_dims": list(det[-1].hidden_dims), "latent_dim": det[-1].latent_dim},
                        metrics={**metrics, "fit_seconds": fit_s, "predict_seconds": pred_s},
                    )

                if sc == "S2":
                    for fam in sorted(np.unique(y_fam)):
                        m = y_fam == fam
                        fam_rows.append({
                            "dataset": ds,
                            "scenario": sc,
                            "detector": det_name,
                            "family": fam,
                            "n_samples": int(m.sum()),
                            "alert_rate": float(alerts[m].mean()),
                        })
                    if det_name == "autoencoder":
                        for ep, (tr_l, va_l) in enumerate(zip(det[-1].train_losses_, det[-1].val_losses_), start=1):
                            loss_rows.append({
                                "dataset": ds,
                                "scenario": sc,
                                "epoch": ep,
                                "train_mse": float(tr_l),
                                "val_mse": float(va_l),
                                "is_best": int(ep == det[-1].best_epoch_),
                            })

                if sc in ("S2", "S4"):
                    for a in ALPHAS:
                        al_a = conformal.alert(pvals, a).astype(int)
                        ma = evaluate.evaluate(y_bin, al_a)
                        conf_rows.append({
                            "dataset": ds,
                            "scenario": sc,
                            "detector": det_name,
                            "alpha": a,
                            "actual_fpr": ma["fpr"],
                            "fpr_ratio": ma["fpr"] / a,
                            "detection_rate": ma["detection_rate"],
                        })

                del det, cal_scores, test_scores
                gc.collect()

            with_hybrid = sc == "S2" or sc.startswith("S3-")
            if with_hybrid and not tracking.pred_path(ds, sc, CLASSIFIER).exists():
                print(f"  bỏ qua phần hệ lai: chưa có dự đoán {CLASSIFIER} của make classify", flush=True)
                with_hybrid = False
            if with_hybrid:
                xgb_pred = _saved_pred(ds, sc, CLASSIFIER, test)
                hyb_if = hybrid.combine(xgb_pred, pvals_by_det["iforest"], alpha)
                hyb_ae = hybrid.combine(xgb_pred, pvals_by_det["autoencoder"], alpha)
                if alpha == B7_ALPHA and tracking.pred_path(ds, sc, "hybrid").exists():
                    n_diff = int((_saved_pred(ds, sc, "hybrid", test) != hyb_if).sum())
                    print(f"  hybrid_iforest khác dự đoán hệ lai đã lưu (B7, α = 0,01) ở {n_diff} dòng", flush=True)

                for arch, yhat in [
                    ("xgb_only", xgb_pred),
                    ("hybrid_iforest", hyb_if),
                    ("hybrid_autoencoder", hyb_ae),
                ]:
                    mh = evaluate.evaluate(y_fam, yhat)
                    zd_dr_h = float((yhat[zd_mask] != config.BENIGN).mean()) if zd_mask is not None else np.nan
                    n_unk = int((yhat == config.UNKNOWN).sum())
                    hyb_rows.append({
                        "dataset": ds,
                        "scenario": sc,
                        "architecture": arch,
                        "alpha": alpha,
                        "detection_rate": mh["detection_rate"],
                        "fpr": mh["fpr"],
                        "macro_f1": mh["macro_f1"],
                        "dr_zeroday": zd_dr_h,
                        "n_unknown": n_unk,
                    })
                    if arch == "hybrid_autoencoder":
                        tracking.log_experiment(
                            "B", "B14", ds, sc, "hybrid-ae",
                            params={"classifier": "xgb", "imbalance": classifiers.DEFAULT_IMBALANCE,
                                    "detector": "autoencoder", "alpha": alpha},
                            metrics=mh,
                        )
                print(
                    f"  hybrid S2/S3: xgb DR={hyb_rows[-3]['detection_rate']:.4f} | "
                    f"hyb_if DR={hyb_rows[-2]['detection_rate']:.4f} (FPR={hyb_rows[-2]['fpr']:.4f}) | "
                    f"hyb_ae DR={hyb_rows[-1]['detection_rate']:.4f} (FPR={hyb_rows[-1]['fpr']:.4f})",
                    flush=True,
                )

            del cal, test, benign_train, pvals_by_det
            gc.collect()

    pd.DataFrame(cmp_rows).to_csv(config.METRICS_DIR / "b14_ae-vs-iforest.csv", index=False)
    if fam_rows:
        pd.DataFrame(fam_rows).to_csv(config.METRICS_DIR / "b14_alert-rate-by-family.csv", index=False)
    if hyb_rows:
        pd.DataFrame(hyb_rows).to_csv(config.METRICS_DIR / "b14_hybrid-ae-vs-iforest.csv", index=False)
    if conf_rows:
        pd.DataFrame(conf_rows).to_csv(config.METRICS_DIR / "b14_conformal-sweep.csv", index=False)
    if loss_rows:
        pd.DataFrame(loss_rows).to_csv(config.METRICS_DIR / "b14_loss-curves.csv", index=False)
    print("\nĐã lưu toàn bộ bảng CSV b14_* vào", config.METRICS_DIR, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", default=None, help="ví dụ S1 S2 S3 S4 (mặc định: tất cả)")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help="giới hạn trên; early stopping (patience = 4) quyết định số epoch thật")
    args = parser.parse_args()
    datasets = list(config.DATASETS) if args.dataset == "all" else [args.dataset]
    run_all(datasets, args.scenarios, args.alpha, args.epochs)


if __name__ == "__main__":
    main()
