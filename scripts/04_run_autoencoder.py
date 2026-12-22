"""Bước 4 (B14, tuỳ chọn): so sánh Autoencoder (PyTorch) với Isolation Forest xuyên suốt S1 → S4.

Chạy: python scripts/04_run_autoencoder.py [--dataset all] [--scenarios S1 S2 S3 S4] [--alpha 0.01] [--epochs 200]
                                           [--device auto] [--profile auto]
      Qua make: make autoencoder

Cần chạy trước: make classify (dự đoán xgb ở S2, S3-* cho phần hệ lai). Như hệ lai B7 (04_run_anomaly_hybrid.py),
tầng 2 dùng dự đoán XGBoost đã lưu chứ không train lại, nên xgb_only và hybrid_iforest trùng số B7, B8 trên mọi máy;
hybrid_iforest được so với dự đoán hệ lai đã lưu của B7 khi --alpha 0.01 (in số dòng khác nhau, phải bằng 0).

Autoencoder theo máy (PROFILES; --device auto chọn "gpu" khi có GPU dùng được, không thì "cpu"):
- cpu: một cấu hình (AE_DEFAULT: tầng ẩn 64-32, latent 16, điểm "mse"), train trên mẫu 200 nghìn flow Benign, early
  stopping sau 4 epoch không giảm: đúng cách chạy C6 (trên Colab 12 nhân ảo khoảng 19 phút cho hai bộ).
- gpu: train mọi cấu hình của AE_GRID trên tối đa GPU_MAX_SAMPLES = 2 triệu flow Benign của train (lấy ngẫu nhiên;
  Benign của UNSW ít hơn nên dùng hết), trừ phần giữ lại để chọn cấu hình; batch lớn hơn, learning rate giảm một nửa
  sau 3 epoch val MSE không giảm, early stopping sau 8 epoch. Mỗi cấu hình chấm bằng cả hai kiểu điểm
  (anomaly.AE_SCORES), tức 8 ứng viên. Mức 2 triệu gấp 10 lần lượt C6 mà giữ thời gian vừa phải: S1 của CIC-2018
  có khoảng 9 triệu flow Benign, phần lớn là bản trùng lặp.
Chọn ứng viên (khi có hơn một), chỉ bằng dữ liệu train, không dùng cal hay test:
  1. Giữ lại SELECT_HOLDOUT phần Benign của train (tối đa SELECT_BENIGN_MAX dòng), không dùng để train.
  2. Ngưỡng của mỗi ứng viên: phân vị 1 − α điểm của nó trên phần Benign giữ lại (tức FPR α, như conformal).
  3. Tấn công trong train của chính kịch bản đó (S3-<họ>: không có họ bị giấu), mỗi họ tối đa SELECT_ATTACK_ROWS dòng;
     họ có ít hơn SELECT_MIN_ROWS dòng không tính. Chọn ứng viên có DR trung bình các họ cao nhất: mỗi họ nặng như
     nhau, để tầng 1 bắt được nhiều kiểu tấn công chứ không chỉ họ đông nhất; bằng nhau thì lấy ứng viên đứng trước.
Benign của train ở mọi S3-<họ> trùng hệt S2, nên các Autoencoder train một lần cho S2 rồi dùng lại ở các S3 (chỉ
bước chọn là khác, vì các họ đã biết khác nhau). Isolation Forest vẫn train lại ở mỗi kịch bản như trước.

Quy ước cô lập:
- Không sửa MODEL_NAMES, không ghi vào results/logs/experiments_A.csv, không ghi đè results/preds/.
- Chỉ ghi nhật ký phần Autoencoder / hybrid-ae vào results/logs/experiments_B.csv với task="B14".
- Xuất 6 bảng CSV vào results/metrics/:
    b14_ae-vs-iforest.csv         so sánh DR, FPR, PR-AUC, FPR@DR95, Macro-F1, DR_zeroday, thời gian S1–S4
    b14_alert-rate-by-family.csv  tỉ lệ cảnh báo theo từng họ tấn công ở S2
    b14_hybrid-ae-vs-iforest.csv  xgb_only vs hybrid_iforest vs hybrid_autoencoder ở S2 và S3-*
    b14_conformal-sweep.csv       quét α ∈ {0.005, 0.01, 0.02, 0.05, 0.10} ở S2 và S4
    b14_loss-curves.csv           đường cong MSE train/val theo epoch của mọi cấu hình, mỗi tập Benign train
    b14_ae-selection.csv          kết quả chọn ứng viên ở mỗi kịch bản (DR từng họ, DR trung bình, AUROC)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
AE_DEFAULT = {"hidden_dims": (64, 32), "latent_dim": 16}
AE_GRID = (                   # cấu hình thử khi có GPU; cấu hình đầu là AE_DEFAULT
    AE_DEFAULT,
    {"hidden_dims": (64, 32), "latent_dim": 8},
    {"hidden_dims": (128, 64), "latent_dim": 16},
    {"hidden_dims": (128, 64), "latent_dim": 32},
)
GPU_MAX_SAMPLES = 2_000_000   # profile gpu: số flow Benign tối đa để train mỗi Autoencoder
PROFILES = {                  # train: tham số thêm cho AutoencoderDetector (còn lại là mặc định của nó)
    "cpu": {"grid": (AE_DEFAULT,), "scores": ("mse",), "train": {}},
    "gpu": {"grid": AE_GRID, "scores": anomaly.AE_SCORES,
            "train": {"max_samples": GPU_MAX_SAMPLES, "batch_size": 2048, "patience": 8, "lr_patience": 3}},
}
SELECT_HOLDOUT = 0.1          # phần Benign của train giữ lại để chọn ứng viên
SELECT_BENIGN_MAX = 200_000   # tối đa chừng này dòng Benign giữ lại
SELECT_ATTACK_ROWS = 20_000   # mỗi họ tấn công của train lấy tối đa chừng này dòng để chọn
SELECT_MIN_ROWS = 50          # họ có ít dòng hơn không tính vào DR trung bình (quá ít để ước lượng)


def _saved_pred(dataset: str, scenario: str, model: str, test: pd.DataFrame) -> np.ndarray:
    """Nhãn dự đoán đã lưu (results/preds) của một mô hình, xếp theo đúng thứ tự dòng của test."""
    saved = tracking.load_preds(dataset, scenario, model).set_index(config.ID_COL)
    return saved.loc[test[config.ID_COL], "y_pred"].to_numpy(dtype=object)


def select_scenarios(available: list[str], wanted: list[str] | None) -> list[str]:
    if not wanted:
        return list(available)
    return [s for s in available if any(s == w or s.startswith(f"{w}-") for w in wanted)]


def candidate_name(cfg: dict, score: str) -> str:
    """Tên ứng viên, ví dụ "64-32/16 mse": tầng ẩn / latent, kiểu điểm."""
    return f"{'-'.join(map(str, cfg['hidden_dims']))}/{cfg['latent_dim']} {score}"


def resolve_device(spec: str, profile: str = "auto") -> tuple[str, str, str]:
    """(device của torch, tên profile, mô tả máy) theo --device, --profile (auto: gpu nếu device là GPU)."""
    import torch

    device = str(anomaly.torch_device(spec))
    on_gpu = device.startswith("cuda")
    machine = f"GPU {torch.cuda.get_device_name(torch.device(device))}" if on_gpu else "CPU"
    return device, (profile if profile != "auto" else "gpu" if on_gpu else "cpu"), machine


def benign_key(benign: pd.DataFrame) -> str:
    """Dấu vân tay của tập Benign train (các row_id đã sắp xếp): hai kịch bản cùng dấu thì dùng chung Autoencoder."""
    return hashlib.sha1(np.sort(benign[config.ID_COL].to_numpy()).tobytes()).hexdigest()


def train_autoencoders(benign: pd.DataFrame, cols: list[str], profile: dict, device: str, epochs: int,
                       alpha: float) -> dict:
    """Train mọi cấu hình của profile trên Benign của train; nếu có hơn một ứng viên thì giữ lại một phần Benign để
    chọn (điểm của từng ứng viên trên phần đó lưu trong "holdout_scores"). Trả về dict mô tả lượt train."""
    n_candidates = len(profile["grid"]) * len(profile["scores"])
    holdout = None
    if n_candidates > 1:
        rng = np.random.default_rng(config.RANDOM_STATE)
        n_hold = min(SELECT_BENIGN_MAX, int(round(len(benign) * SELECT_HOLDOUT)))
        mask = np.zeros(len(benign), dtype=bool)
        mask[rng.choice(len(benign), size=n_hold, replace=False)] = True
        holdout, benign = benign[mask], benign[~mask]
    models = []
    for cfg in profile["grid"]:
        det = anomaly.make_detector("autoencoder", seed=config.RANDOM_STATE)
        det[-1].set_params(epochs=epochs, device=device, **profile["train"], **cfg)
        t0 = time.perf_counter()
        det.fit(benign[cols])
        fit_s = time.perf_counter() - t0
        ae = det[-1]
        hold_scores = {}
        if holdout is not None:
            for score in profile["scores"]:
                ae.set_params(score=score)
                hold_scores[score] = anomaly.anomaly_score(det, holdout[cols])
        print(f"  autoencoder {candidate_name(cfg, '').strip():>9}: {len(ae.train_losses_)} epoch, tốt nhất "
              f"{ae.best_epoch_} (val MSE {ae.val_losses_[ae.best_epoch_ - 1]:.5f}), {fit_s:.0f} s", flush=True)
        models.append({"config": cfg, "pipe": det, "fit_seconds": fit_s, "holdout_scores": hold_scores})
    return {"models": models, "scores": profile["scores"], "n_fit": len(benign),
            "n_holdout": 0 if holdout is None else len(holdout), "alpha": alpha}


def choose_candidate(trained: dict, attacks: pd.DataFrame, cols: list[str], alpha: float) -> tuple[dict, str, list]:
    """Chọn (mô hình, kiểu điểm) theo DR trung bình các họ tấn công của train tại ngưỡng FPR α trên Benign giữ lại.
    Trả về (mô hình, kiểu điểm, các dòng của b14_ae-selection.csv). Chỉ có một ứng viên thì không chấm, chọn luôn."""
    families = attacks[config.LABEL_FAMILY].astype(str).to_numpy()
    counts = pd.Series(families).value_counts()
    counted = sorted(f for f, n in counts.items() if n >= SELECT_MIN_ROWS)
    candidates = [(model, score) for model in trained["models"] for score in trained["scores"]]
    rows, best_key, best = [], None, candidates[0]
    for order, (model, score) in enumerate(candidates):
        ae = model["pipe"][-1]
        row = {"config": candidate_name(model["config"], score),
               "hidden_dims": "-".join(map(str, model["config"]["hidden_dims"])),
               "latent_dim": model["config"]["latent_dim"], "score": score, "best_epoch": ae.best_epoch_,
               "n_epochs": len(ae.train_losses_), "fit_seconds": model["fit_seconds"], "n_fit": trained["n_fit"],
               "n_holdout": trained["n_holdout"], "n_attack": len(attacks)}
        if len(candidates) > 1:
            ae.set_params(score=score)
            benign_s = model["holdout_scores"][score]
            attack_s = anomaly.anomaly_score(model["pipe"], attacks[cols])
            threshold = np.quantile(benign_s, 1 - alpha)
            dr = {f: round(float((attack_s[families == f] > threshold).mean()), 6) for f in sorted(counts.index)}
            row.update(holdout_fpr=float((benign_s > threshold).mean()),
                       macro_dr=float(np.mean([dr[f] for f in counted])) if counted else np.nan,
                       dr=float((attack_s > threshold).mean()) if len(attack_s) else np.nan,
                       auroc=_auroc(benign_s, attack_s), dr_by_family=json.dumps(dr),
                       families_counted=",".join(counted))
            key = (row["macro_dr"], -order)
            if best_key is None or key > best_key:
                best_key, best = key, (model, score)
        rows.append(row)
    model, score = best
    model["pipe"][-1].set_params(score=score)
    chosen = candidate_name(model["config"], score)
    for row in rows:
        row["selected"] = row["config"] == chosen
    return model, score, rows


def _auroc(benign_scores: np.ndarray, attack_scores: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(attack_scores) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(benign_scores)), np.ones(len(attack_scores))]
    return float(roc_auc_score(y, np.r_[benign_scores, attack_scores]))


def attack_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Tấn công của train để chọn ứng viên: mỗi họ tối đa SELECT_ATTACK_ROWS dòng (lấy ngẫu nhiên, seed cố định)."""
    attacks = train[train[config.LABEL_BIN] == 1]
    parts = [g if len(g) <= SELECT_ATTACK_ROWS else g.sample(SELECT_ATTACK_ROWS, random_state=config.RANDOM_STATE)
             for _, g in attacks.groupby(config.LABEL_FAMILY, observed=True, sort=True)]
    return pd.concat(parts) if parts else attacks


def run_all(datasets: list[str], wanted_scenarios: list[str] | None, alpha: float, epochs: int,
            device_spec: str = "auto", profile_spec: str = "auto") -> None:
    config.ensure_dirs()
    device, profile_name, machine = resolve_device(device_spec, profile_spec)
    profile = PROFILES[profile_name]
    print(f"Autoencoder chạy trên {machine}: profile {profile_name}, "
          f"{len(profile['grid']) * len(profile['scores'])} ứng viên", flush=True)
    cmp_rows: list[dict] = []
    fam_rows: list[dict] = []
    hyb_rows: list[dict] = []
    conf_rows: list[dict] = []
    loss_rows: list[dict] = []
    sel_rows: list[dict] = []

    for ds in datasets:
        scenarios = select_scenarios(splits.available_scenarios(ds), wanted_scenarios)
        trained, trained_key, trained_on = None, None, None
        for sc in scenarios:
            print(f"\n=== [{ds} · {sc}] ===", flush=True)
            parts = splits.load_scenario(ds, sc)
            train, cal, test = parts["train"], parts["cal"], parts["test"]
            del parts
            benign_train = train[train[config.LABEL_BIN] == 0]
            attacks = attack_sample(train)
            del train                   # chỉ cần Benign và mẫu tấn công của train: XGBoost lấy từ dự đoán đã lưu
            cols = preprocessing.feature_columns(benign_train)
            y_bin = test[config.LABEL_BIN].to_numpy()
            y_fam = test[config.LABEL_FAMILY].astype(str).to_numpy()
            zd_family = sc.removeprefix("S3-") if sc.startswith("S3-") else None
            zd_mask = (y_fam == zd_family) if zd_family is not None else None

            key = benign_key(benign_train)
            if key != trained_key:
                trained = None          # giải phóng các Autoencoder của tập Benign trước (RAM, bộ nhớ GPU)
                gc.collect()
                _empty_gpu_cache()
                trained = train_autoencoders(benign_train, cols, profile, device, epochs, alpha)
                trained_key, trained_on = key, sc
                for model in trained["models"]:
                    ae = model["pipe"][-1]
                    for ep, (tr_l, va_l, lr) in enumerate(zip(ae.train_losses_, ae.val_losses_, ae.lrs_), start=1):
                        loss_rows.append({"dataset": ds, "scenario": sc,
                                          "config": candidate_name(model["config"], "").strip(), "epoch": ep,
                                          "train_mse": float(tr_l), "val_mse": float(va_l), "lr": lr,
                                          "is_best": int(ep == ae.best_epoch_)})
            else:
                print(f"  autoencoder: Benign của train trùng {trained_on}, dùng lại các mô hình đã train", flush=True)
            ae_model, ae_score, rows = choose_candidate(trained, attacks, cols, alpha)
            ae_name = candidate_name(ae_model["config"], ae_score)
            sel_rows += [{"dataset": ds, "scenario": sc, "trained_on": trained_on, **row} for row in rows]
            if len(rows) > 1:
                chosen = next(r for r in rows if r["selected"])
                print(f"  chọn {ae_name}: DR trung bình {chosen['macro_dr']:.4f} trên các họ "
                      f"{chosen['families_counted']} của train (FPR {chosen['holdout_fpr']:.4f} trên "
                      f"{trained['n_holdout']:,} dòng Benign giữ lại)", flush=True)

            pvals_by_det: dict[str, np.ndarray] = {}
            for det_name in DETECTORS:
                if det_name == "autoencoder":
                    det, fit_s = ae_model["pipe"], ae_model["fit_seconds"]
                else:
                    det = anomaly.make_detector(det_name, seed=config.RANDOM_STATE)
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
                is_ae = det_name == "autoencoder"
                best_ep = int(det[-1].best_epoch_) if is_ae else np.nan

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
                    "ae_config": ae_name if is_ae else "",
                    "ae_n_fit": trained["n_fit"] if is_ae else np.nan,
                    "ae_trained_on": trained_on if is_ae else "",
                    "device": machine if is_ae else "CPU",
                })
                print(
                    f"  {det_name:11s}: DR={metrics['detection_rate']:.4f}, FPR={metrics['fpr']:.4f}, "
                    f"PR-AUC={metrics['pr_auc']:.4f}, fit={fit_s:.1f}s, pred={pred_s:.1f}s"
                    + (f", DR_zd={zd_dr:.4f}" if zd_mask is not None else "")
                    + (f", best_ep={best_ep}" if is_ae else ""),
                    flush=True,
                )

                if is_ae:
                    tracking.log_experiment(
                        "B", "B14", ds, sc, "autoencoder",
                        params={"alpha": alpha, "epochs": epochs, "best_epoch": best_ep,
                                "hidden_dims": list(det[-1].hidden_dims), "latent_dim": det[-1].latent_dim,
                                "score": ae_score, "profile": profile_name, "device": machine,
                                "n_fit": trained["n_fit"], "trained_on": trained_on,
                                "candidates": len(rows)},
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
                                    "detector": "autoencoder", "alpha": alpha, "ae_config": ae_name},
                            metrics=mh,
                        )
                print(
                    f"  hybrid S2/S3: xgb DR={hyb_rows[-3]['detection_rate']:.4f} | "
                    f"hyb_if DR={hyb_rows[-2]['detection_rate']:.4f} (FPR={hyb_rows[-2]['fpr']:.4f}) | "
                    f"hyb_ae DR={hyb_rows[-1]['detection_rate']:.4f} (FPR={hyb_rows[-1]['fpr']:.4f})",
                    flush=True,
                )

            del cal, test, benign_train, attacks, pvals_by_det
            gc.collect()
        trained = None
        gc.collect()
        _empty_gpu_cache()

    pd.DataFrame(cmp_rows).to_csv(config.METRICS_DIR / "b14_ae-vs-iforest.csv", index=False)
    for name, rows in (("b14_alert-rate-by-family", fam_rows), ("b14_hybrid-ae-vs-iforest", hyb_rows),
                       ("b14_conformal-sweep", conf_rows), ("b14_loss-curves", loss_rows),
                       ("b14_ae-selection", sel_rows)):
        if rows:
            pd.DataFrame(rows).to_csv(config.METRICS_DIR / f"{name}.csv", index=False)
    print("\nĐã lưu toàn bộ bảng CSV b14_* vào", config.METRICS_DIR, flush=True)


def _empty_gpu_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", default=None, help="ví dụ S1 S2 S3 S4 (mặc định: tất cả)")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help="giới hạn trên; early stopping quyết định số epoch thật")
    parser.add_argument("--device", default="auto", help="auto (GPU nếu có), cpu hoặc cuda")
    parser.add_argument("--profile", choices=["auto", *PROFILES], default="auto",
                        help="auto: gpu nếu chạy trên GPU, không thì cpu (như C6); ép gpu trên CPU chỉ để thử")
    args = parser.parse_args()
    datasets = list(config.DATASETS) if args.dataset == "all" else [args.dataset]
    start = time.perf_counter()
    run_all(datasets, args.scenarios, args.alpha, args.epochs, args.device, args.profile)
    print(f"Xong sau {(time.perf_counter() - start) / 60:.0f} phút", flush=True)


if __name__ == "__main__":
    main()
