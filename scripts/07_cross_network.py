"""Bước 7 (C8): S4 trên ba mạng, thêm NF-ToN-IoT-v2, để tách lối tắt riêng của một mạng với lối tắt mang tính hệ thống.
Phụ trách: A

Chạy: python scripts/07_cross_network.py transfer                        # quy tắc của từng cột, từng nhóm cột
      python scripts/07_cross_network.py shift                           # KS, adversarial validation cho ba cặp mạng
      python scripts/07_cross_network.py models [--source unsw]          # mọi mô hình trên sáu chiều
      python scripts/07_cross_network.py ablation [--source unsw+toniot] # bỏ từng nhóm cột, train lại XGBoost
      python scripts/07_cross_network.py report                          # bảng và hình từ kết quả các phần trên
      Cả năm phần, chạy tiếp được khi bị ngắt: python scripts/run_all.py --set c8
      Trên Google Colab: colab/s4_ba_mang_colab.ipynb
Cần trước: data/processed/{bộ}.parquet và data/splits/{bộ}_S4.parquet của cả ba mạng (scripts/01, 02).

- transfer: cây quyết định nhỏ chỉ thấy một cột, hoặc một nhóm nghi là lối tắt, train trên một mạng rồi test trong
  chính mạng đó và trên hai mạng kia (cross.rule_transfer); kèm số flow mỗi mạng, số flow trùng y hệt giữa hai mạng
  và giá trị phổ biến nhất theo nhãn.
- models: 7 bộ phân loại (nhãn nhị phân như S4 gốc), 4 bộ phát hiện bất thường với ngưỡng conformal, hệ lai. Mỗi mô
  hình train một lần trên một mạng, test trên cả hai mạng kia.
- ablation: như A10 (đủ cột, bỏ từng nhóm, bỏ mọi nhóm; thêm REPEATS tập con 90% của tập train), test trên mọi mạng
  không dùng để train. Nguồn là một mạng thì chạy thêm trong chính mạng đó (chia 70/30 như S2, nhãn nhị phân), để biết
  bỏ nhóm cột mất bao nhiêu khi không chuyển mạng. Nguồn là hai mạng: xem cross.training_set.
- report: ghép hai bằng chứng và phân loại từng nhóm cột (cross.classify_groups). Hai chiều UNSW ↔ CIC-2018 đã có ở
  A6, A10, B5, B7 được chạy lại ở đây để có thêm ROC-AUC; phần này so chúng với kết quả đã lưu trong repo.
Mỗi lần đánh giá là một dòng nhật ký task C8 trong experiments_A.csv: dataset là mạng dùng để train, params.test là
mạng dùng để test. Không lưu file dự đoán (khoảng 25 MB mỗi mô hình mỗi chiều).
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import conformal, config, cross, evaluate, explain, plots, preprocessing, shift, splits, tracking  # noqa: E402
from src.models import anomaly, classifiers, hybrid  # noqa: E402

TASK = "C8"
MODEL = "xgb"                   # như A10
HYBRID_DETECTOR = "iforest"     # như scripts/04_run_anomaly_hybrid.py
ALPHA = 0.01
SHAP_ROWS = 2_000               # như A10
REPEATS = 5                     # như A10 ở S4
FRAC = 0.9
METRICS = ("roc_auc", "pr_auc", "macro_f1", "detection_rate", "fpr", "fpr_at_dr95")
GROUP_NAMES = {"ttl": "TTL (2 cột)", "port": "cổng đích", "l7": "L7_PROTO", "duration": "FLOW_DURATION",
               "window": "cửa sổ TCP (2 cột)", explain.ALL_GROUPS: "cả 5 nhóm (7 cột)"}
MODEL_LABELS = {"lr": "Logistic Regression", "nb": "Naive Bayes", "knn": "KNN", "dt": "Decision Tree", "svm": "SVM",
                "rf": "Random Forest", "xgb": "XGBoost", "iforest": "Isolation Forest", "ocsvm": "One-Class SVM",
                "lof": "LOF", "kmeans": "K-Means"}


def load(names) -> dict[str, pd.DataFrame]:
    start = time.perf_counter()
    frames = {n: cross.load_network(n) for n in names}
    for n, df in frames.items():
        print(f"{n}: {len(df):,} flow sau khử trùng lặp, {(df[config.LABEL_BIN] == 1).mean():.1%} là tấn công")
    print(f"nạp dữ liệu: {time.perf_counter() - start:.0f} s", flush=True)
    return frames


def save(table: pd.DataFrame, name: str, index: bool = False) -> None:
    path = config.METRICS_DIR / f"c8_{name}.csv"
    table.to_csv(path, index=index, float_format="%.6g")
    print(f"Đã lưu {path.name}: {len(table)} dòng", flush=True)


# ------------------------------------------------------------------ các phần chạy
def run_transfer() -> None:
    frames = load(cross.NETWORKS)
    save(cross.describe(frames), "networks", index=True)
    same = cross.overlap(frames)
    save(same, "overlap")
    print(same.to_string(index=False), flush=True)
    groups = cross.group_columns(frames[cross.NETWORKS[0]])
    save(cross.top_values(frames, [c for cols in groups.values() for c in cols]), "top-values")
    start = time.perf_counter()
    by_group = cross.rule_transfer(frames, groups).assign(kind="nhóm")
    columns = preprocessing.feature_columns(frames[cross.NETWORKS[0]].drop(columns="split"))
    by_column = cross.rule_transfer(frames, {c: [c] for c in columns}, sources=cross.NETWORKS).assign(kind="cột")
    save(pd.concat([by_group, by_column], ignore_index=True), "rule-transfer")
    print(by_group.pivot_table(index="name", columns=["source", "test"], values="roc_auc", sort=False)
          .round(3).to_string())
    print(f"cây quyết định: {time.perf_counter() - start:.0f} s", flush=True)


def run_shift() -> None:
    benign = {n: cross.benign(df) for n, df in load(cross.NETWORKS).items()}
    adversarial, ks = [], []
    for a, b in combinations(cross.NETWORKS, 2):
        auc, importance = shift.adversarial_validation(benign[a], benign[b])
        adversarial.append(importance.rename_axis("feature").reset_index(name="importance")
                           .assign(network_a=a, network_b=b, cv_auc=auc))
        table = shift.ks_table(benign[a], benign[b]).assign(network_a=a, network_b=b)
        ks.append(table)
        print(f"{a} – {b}: adversarial validation AUC {auc:.6f}; {(table['statistic'] >= 0.5).sum()} trong "
              f"{len(table)} cột có KS ≥ 0,5", flush=True)
    save(pd.concat(adversarial, ignore_index=True), "adv-validation")
    save(pd.concat(ks, ignore_index=True), "ks-table")


def run_models(source: str) -> None:
    frames = load((source, *cross.targets(source)))
    train = cross.training_set(frames, source)
    cal = frames[source][frames[source]["split"] == "cal"]
    tests = {t: frames[t] for t in cross.targets(source)}
    cols = preprocessing.feature_columns(train)
    start = time.perf_counter()

    def log(model: str, test: str, y_pred, score=None, **params) -> None:
        df = tests[test]
        metrics = evaluate.evaluate(df[config.LABEL_BIN], y_pred, score)
        alert = pd.Series(np.asarray(y_pred) != 0).groupby(df[config.LABEL_FAMILY].astype(str).to_numpy()).mean()
        metrics["family_alert_rate"] = {k: round(float(v), 6) for k, v in alert.items()}
        tracking.log_experiment("A", TASK, source, "S4", model, params={"part": "models", "test": test, **params},
                                metrics=metrics)
        print(f"{source} → {test} {model:<8} ROC-AUC {metrics.get('roc_auc', float('nan')):.4f}, "
              f"PR-AUC {metrics.get('pr_auc', float('nan')):.4f}, DR {metrics['detection_rate']:.4f}, "
              f"FPR {metrics['fpr']:.4f}; {(time.perf_counter() - start) / 60:.0f} phút", flush=True)

    clf_pred = {}
    for name in classifiers.MODEL_NAMES:
        fit_on = classifiers.training_rows(train, name)
        model = classifiers.make_classifier(name).fit(fit_on[cols], fit_on[config.LABEL_BIN])
        for test, df in tests.items():
            y_pred, score = classifiers.predict_with_score(model, df[cols])
            log(name, test, y_pred, score, n_train=len(fit_on), imbalance=classifiers.DEFAULT_IMBALANCE)
            if name == MODEL:
                clf_pred[test] = y_pred
        del model

    benign_train = train[train[config.LABEL_BIN] == 0]
    for name in anomaly.MODEL_NAMES:
        detector = anomaly.make_detector(name)
        detector.fit(benign_train[cols])
        cal_scores = anomaly.anomaly_score(detector, cal[cols])
        for test, df in tests.items():
            pvalues = conformal.conformal_pvalues(cal_scores, anomaly.anomaly_score(detector, df[cols]))
            log(name, test, conformal.alert(pvalues, ALPHA).astype(int), 1 - pvalues, n_train=len(benign_train),
                alpha=ALPHA)
            if name == HYBRID_DETECTOR:
                y_hybrid = hybrid.combine(clf_pred[test], pvalues, ALPHA, benign_label=0, unknown_label=1)
                log("hybrid", test, y_hybrid, classifier=MODEL, detector=name, alpha=ALPHA)
        del detector


def run_ablation(source: str) -> None:
    frames = load((*cross.members(source), *cross.targets(source)))
    start = time.perf_counter()

    def logger(scenario: str, shap_rows: int):
        def log(row: dict) -> None:
            params = {"part": "ablation", "test": row["test"], "dropped": row["dropped"], "repeat": row["repeat"],
                      "excluded": row["excluded"], "n_features": row["n_features"], "n_train": row["n_train"],
                      "train_frac": 1.0 if row["repeat"] == 0 else FRAC, "target": config.LABEL_BIN,
                      "n_shap": shap_rows if row["repeat"] == 0 else 0}
            metrics = {k: v for k, v in row.items() if k not in params}
            tracking.log_experiment("A", TASK, source, scenario, MODEL, params=params, metrics=metrics)
            print(f"{source} → {row['test']} bỏ {row['dropped']:<8} lần {row['repeat']}: ROC-AUC {row['roc_auc']:.4f}, "
                  f"PR-AUC {row['pr_auc']:.4f}; fit {row['fit_seconds']:.0f} s; "
                  f"{(time.perf_counter() - start) / 60:.0f} phút", flush=True)
        return log

    if source in cross.NETWORKS:                    # trong chính mạng đó: chia như S2
        held = splits.holdout(frames[source])
        flows = frames[source].drop(columns="split")
        explain.shortcut_ablation(flows[~held], {source: flows[held]}, target=config.LABEL_BIN, model_name=MODEL,
                                  callback=logger("S2", 0))
        del flows
    train = cross.training_set(frames, source)
    tests = {t: frames[t] for t in cross.targets(source)}
    del frames
    explain.shortcut_ablation(train, tests, target=config.LABEL_BIN, model_name=MODEL, shap_rows=SHAP_ROWS,
                              repeats=REPEATS, frac=FRAC, callback=logger("S4", SHAP_ROWS))


# ------------------------------------------------------------------ bảng và hình
def load_runs() -> pd.DataFrame:
    """Nhật ký C8, mỗi dòng một lần đánh giá, params và metrics tách thành cột; chạy lại thì giữ dòng mới nhất."""
    log = tracking.load_experiments()
    log = log[log["task"] == TASK].reset_index(drop=True)
    if log.empty:
        raise SystemExit("Chưa có kết quả C8 trong nhật ký: chạy phần models và ablation trước.")
    parts = [pd.DataFrame(log[c].map(json.loads).tolist()) for c in ("params", "metrics")]
    runs = pd.concat([log[["dataset", "scenario", "model"]].rename(columns={"dataset": "source"}), *parts], axis=1)
    return runs.drop_duplicates(["source", "scenario", "model", "part", "test", "dropped", "repeat"], keep="last")


def check_against_repo(runs: pd.DataFrame) -> None:
    """Hai chiều UNSW ↔ CIC-2018 phải ra đúng kết quả đã có trong repo (A6, A10, B5): cùng dữ liệu, seed, mô hình."""
    old_dir = config.ROOT / "results"
    models, log_file = old_dir / "metrics" / "b15_all-results.csv", old_dir / "logs" / "experiments_A.csv"
    if not (models.exists() and log_file.exists()):
        print("Không có kết quả cũ trong repo để đối chiếu")
        return
    pair = runs[runs["source"].isin(config.DATASETS) & runs["test"].isin(config.DATASETS) & (runs["scenario"] == "S4")]
    old = pd.read_csv(models).query("scenario == 'S4'").rename(columns={"dataset": "source"})
    both = pair[pair["part"] == "models"].merge(old, on=["source", "model"], suffixes=("", "_old"))
    old = pd.read_csv(log_file).query("task == 'A10' and scenario == 'S4'").reset_index(drop=True)
    old = pd.concat([old["dataset"].rename("source"), pd.DataFrame(old["params"].map(json.loads).tolist())
                     .reindex(columns=["dropped", "repeat"]),
                     old["metrics"].map(lambda m: json.loads(m)["pr_auc"]).rename("pr_auc_old")], axis=1)
    old = old.fillna({"repeat": 0}).drop_duplicates(["source", "dropped", "repeat"], keep="last")
    drops = pair[pair["part"] == "ablation"].merge(old, on=["source", "dropped", "repeat"])
    for name, table, metric in (("mô hình (detection rate)", both, "detection_rate"),
                                ("mô hình (PR-AUC)", both, "pr_auc"), ("bỏ nhóm cột (PR-AUC)", drops, "pr_auc")):
        gap = (table[metric] - table[f"{metric}_old"]).abs()
        note = "" if gap.max() < 0.005 else "  CẢNH BÁO: lệch nhiều, kiểm tra dữ liệu và phiên bản thư viện"
        print(f"Đối chiếu kết quả cũ, {name}: {gap.notna().sum()} giá trị, lệch lớn nhất {gap.max():.6f}{note}")


def run_report() -> None:
    runs = load_runs()
    transfer = pd.read_csv(config.METRICS_DIR / "c8_rule-transfer.csv")
    check_against_repo(runs)
    networks = pd.read_csv(config.METRICS_DIR / "c8_networks.csv", index_col="network")

    # 1. Mọi mô hình trên sáu chiều
    models = runs[runs["part"] == "models"].copy()
    models["attack_share"] = models["test"].map(networks["attack_share"])      # PR-AUC của điểm ngẫu nhiên
    save(models[["source", "test", "model", "attack_share", *METRICS]], "s4-models")
    family = pd.DataFrame(models["family_alert_rate"].tolist(), index=models.index)
    save(pd.concat([models[["source", "test", "model"]], family], axis=1), "family-alert-rate")
    order = pd.MultiIndex.from_tuples([(s, t) for s in cross.NETWORKS for t in cross.targets(s)])
    auc = (models.pivot_table(index="model", columns=["source", "test"], values="roc_auc")
           .reindex(index=[m for m in MODEL_LABELS if m in set(models["model"])], columns=order))
    print("\nROC-AUC ở S4:\n", auc.round(3).to_string(), sep="")

    # 2. Bỏ từng nhóm cột
    ablation = runs[(runs["part"] == "ablation") & (runs["scenario"] == "S4")]
    effect = cross.group_effect(ablation)
    save(effect, "ablation")
    share = ablation[ablation["repeat"] == 0].set_index(["source", "test", "dropped"])["shap_share"]
    save(pd.DataFrame(share.tolist(), index=share.index), "shap-share", index=True)
    inside = runs[(runs["part"] == "ablation") & (runs["scenario"] == "S2")]
    save(inside[["source", "dropped", "n_features", *METRICS]], "in-network")

    # 3. Train trên một mạng so với hai mạng, cùng mạng test
    whole = ablation[(ablation["repeat"] == 0) & ablation["dropped"].isin([explain.NO_GROUP, explain.ALL_GROUPS])]
    two = whole.pivot_table(index=["test", "source"], columns="dropped", values=["roc_auc", "pr_auc"])
    save(two.set_axis([f"{m}_{d}" for m, d in two.columns], axis=1), "two-networks", index=True)

    # 4. Từng cột: bao nhiêu trong sáu chiều quy tắc còn đúng, bao nhiêu chiều đảo lại
    column = transfer[transfer["kind"] == "cột"]
    out = column[column["source"] != column["test"]].groupby("name", sort=False)["roc_auc"]
    columns = pd.DataFrame({"n_kept": out.agg(lambda v: int((v >= cross.TRANSFER_AUC).sum())),
                            "n_reversed": out.agg(lambda v: int((v <= 1 - cross.TRANSFER_AUC).sum())),
                            "mean_outside": out.mean(), "min_outside": out.min()})
    own = column[column["source"] == column["test"]].pivot_table(index="name", columns="source", values="roc_auc")
    save(own.add_prefix("in_").join(columns).sort_values("mean_outside", ascending=False), "columns", index=True)

    # 5. Phân loại nhóm cột
    by_group = transfer[transfer["kind"] == "nhóm"]
    table = cross.classify_groups(by_group, effect)
    save(table, "groups", index=True)
    print("\nPhân loại nhóm cột:\n", table.round(3).to_string(), "\n", sep="")

    # Hình
    plots.setup_style()
    shown = [g for g in GROUP_NAMES if g in set(effect["dropped"])]
    one = effect["source"].isin(cross.NETWORKS)
    order = pd.MultiIndex.from_tuples([(s, t) for s in cross.NETWORKS for t in (s, *cross.targets(s))])
    rules = by_group.pivot_table(index="name", columns=["source", "test"], values="roc_auc", sort=False)
    names = cross.NETWORK_NAMES
    figures = {
        "rule-transfer": plots.plot_auc_matrix(rules[order], GROUP_NAMES, names),
        "s4-models": plots.plot_auc_matrix(auc, MODEL_LABELS, names),
    }
    for name, part in (("ablation", effect[one]), ("ablation-two-networks", effect[~one])):
        if len(part):
            figures[name] = plots.plot_group_effect(part, shown, GROUP_NAMES, names)
    for name, fig in figures.items():
        print("Đã lưu", plots.save_fig(fig, f"c8_{name}").name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["transfer", "shift", "models", "ablation", "report"])
    parser.add_argument("--source", choices=cross.SOURCES,
                        help="mạng dùng để train, cho models (một mạng) và ablation (một hoặc hai mạng); mặc định: mọi "
                             "nguồn")
    args = parser.parse_args()
    if args.source and args.part not in ("models", "ablation"):
        parser.error(f"--source không dùng với {args.part}")
    if args.part == "models" and args.source and args.source not in cross.NETWORKS:
        parser.error("models chỉ train trên một mạng")
    config.ensure_dirs()
    if args.part in ("models", "ablation"):
        run = run_models if args.part == "models" else run_ablation
        for source in [args.source] if args.source else (cross.NETWORKS if args.part == "models" else cross.SOURCES):
            run(source)
    else:
        {"transfer": run_transfer, "shift": run_shift, "report": run_report}[args.part]()


if __name__ == "__main__":
    main()
