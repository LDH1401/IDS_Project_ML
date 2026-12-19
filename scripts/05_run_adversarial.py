"""Bước 5: tấn công đối kháng và phòng vệ.  Phụ trách: A (A12, A13); B (B12)

Mức 1 (A12): tấn công bộ phân loại, đo Recall theo ε.
Mức 2 (B12): cho các flow đã né bộ phân loại đi qua bộ phát hiện bất thường, đo tỉ lệ bị bắt lại.
Mức 3 (C3, tuỳ chọn): tấn công thích ứng nhắm cả hệ lai.

Chạy: python scripts/05_run_adversarial.py [--dataset unsw] [--parts a12 a13 b12] [--n-flows 1000]
      Qua make: make attack. Chỉ B12 (cần adv_{bộ}.parquet của phần a12): --parts b12
Threat model và ràng buộc: src/attacks.py, notebook A04 mục 1. Kịch bản S2, mỗi bộ:
  1. (A12) Đối chiếu định nghĩa cột dẫn xuất với mọi dòng S2 (attacks.check_derived) → a12_derived-check.csv
  2. Train SVM, RF, XGBoost như make classify (SVM trên mẫu classifiers.training_rows), dự đoán toàn bộ tập test,
     so với dự đoán đã lưu của make classify nếu có. Chọn N_ATTACK_FLOWS flow tấn công của tập test mà cả ba mô
     hình đều phát hiện đúng (ngẫu nhiên đều, seed 42): một mẫu chung cho mọi mô hình, mọi ε và cho A13.
  3. (A12) Mỗi mô hình × threat (volume, stack) × ε trong EPS_LIST × cách tấn công (random: N_TRIES điểm ngẫu
     nhiên mỗi flow; greedy): số flow né được, Recall trên mẫu (= 1 − tỉ lệ né), số truy vấn
     → a12_recall-vs-eps.csv; tỉ lệ né theo họ (greedy) → a12_evasion-by-family.csv; nhật ký task A12, một dòng
     mỗi mô hình × threat × cách tấn công. Riêng XGBoost, greedy: cột bị sửa ở các flow đã né → a12_changes.csv,
     mọi flow đã tấn công kèm cờ evaded → data/processed/adv_{bộ}.parquet cho B12 (cấu trúc: data/README.md).
  4. (A13) Phòng vệ cho XGBoost, đánh giá trên cùng mẫu flow: adversarial training ROUNDS vòng (mỗi vòng tấn công
     greedy N_TRAIN_FLOWS flow tấn công của tập train, threat THREAT_TRAIN, ε = EPS_TRAIN), đối chứng thêm cùng số
     mẫu nhiễu ngẫu nhiên trong cùng miền ràng buộc, feature squeezing các cột kẻ tấn công làm thay đổi, bỏ các
     cột attacker_settable. Mỗi mô hình: macro-F1, DR, FPR, PR-AUC trên toàn bộ tập test, Recall trên mẫu khi
     chưa tấn công và dưới tấn công greedy (hai threat, ε trong EPS_DEFENSE) → a13_defenses.csv, nhật ký task A13;
     cột bị sửa ở các flow đã né mô hình đã phòng vệ → a13_changes.csv.
  5. (B12) Mọi flow trong adv_{bộ}.parquet đi qua từng bộ phát hiện bất thường của bước 4: train lại như make
     anomaly (Benign của train S2, cùng seed), p-value conformal theo tập cal, báo động khi p ≤ ALPHA; so báo động
     trên tập test với dự đoán make anomaly đã lưu nếu có. Mỗi bộ phát hiện × threat × ε: số flow né được XGBoost,
     số và tỉ lệ flow trong đó bị báo động (bắt lại), tỉ lệ báo động trên chính các flow đó trước khi bị sửa,
     Recall trên mẫu của XGBoost và của hệ lai (flow XGBoost cho là Benign mà bộ phát hiện báo động thành cảnh báo
     "chưa xác định", như hybrid.combine) → b12_recapture.csv; theo họ → b12_recapture-by-family.csv; nhật ký
     task B12 (experiments_B.csv), một dòng mỗi bộ phát hiện.
Thời gian trên máy 4 nhân: khoảng 21 phút cho a12, a13 cả hai bộ, RAM đỉnh 2,6 GB; riêng b12 dưới 1 phút,
RAM đỉnh khoảng 3 GB.
"""
import argparse
import functools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import attacks, config, conformal, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import anomaly, classifiers  # noqa: E402

EPS_LIST = (0.0, 0.05, 0.10, 0.20, 0.50)
ATTACKED_MODELS = ("svm", "rf", "xgb")
SCENARIO = "S2"
N_ATTACK_FLOWS = 1_000    # chỉ tấn công một phần nhỏ vì mỗi flow cần nhiều truy vấn
METHODS = ("random", "greedy")
N_TRIES = 50              # random_attack: số điểm ngẫu nhiên tối đa mỗi flow
GREEDY = {"step": 0.25, "max_iter": 20}
DEFENDED_MODEL = "xgb"    # tốt nhất ở S2 cả hai bộ (A02 mục 1): lưu flow đã né cho B12, phòng vệ ở A13
CLEAN_METRICS = ("macro_f1", "detection_rate", "fpr", "pr_auc")

# A13
ROUNDS = 3
N_TRAIN_FLOWS = 2_000     # số flow tấn công của tập train bị tấn công mỗi vòng adversarial training
THREAT_TRAIN, EPS_TRAIN = "stack", 0.2
EPS_DEFENSE = (0.2, 0.5)
SQUEEZE_BASE = 2.0

# B12: bộ phát hiện bất thường và ngưỡng như bước 4 (scripts/04_run_anomaly_hybrid.py: HYBRID_DETECTOR, ALPHA)
DETECTORS = anomaly.MODEL_NAMES
HYBRID_DETECTOR = "iforest"
ALPHA = 0.01

PARTS = ("a12", "a13", "b12")
OUTPUTS = {"derived": "a12_derived-check", "recall": "a12_recall-vs-eps", "families": "a12_evasion-by-family",
           "changes": "a12_changes", "defenses": "a13_defenses", "defense_changes": "a13_changes",
           "recapture": "b12_recapture", "recapture_families": "b12_recapture-by-family"}
BENIGN = config.BENIGN


def run(dataset: str, parts: list[str], n_flows: int) -> dict[str, pd.DataFrame]:
    data = splits.load_scenario(dataset, SCENARIO)
    train, test = data["train"], data["test"].reset_index(drop=True)
    y = classifiers.target_col(SCENARIO)
    cols = preprocessing.feature_columns(train)
    out = {}
    if "a12" in parts:
        rows = pd.concat([data[part][cols] for part in ("train", "cal", "test")], ignore_index=True)
        out["derived"] = attacks.check_derived(rows)
        out["derived"].insert(0, "dataset", dataset)
        del rows
    del data

    models, clean, detected = {}, {}, {}
    for name in ATTACKED_MODELS:
        fit_on = classifiers.training_rows(train, name)
        start = time.perf_counter()
        models[name] = classifiers.make_classifier(name).fit(fit_on[cols], fit_on[y])
        fit_seconds = time.perf_counter() - start
        y_pred, score = classifiers.predict_with_score(models[name], test[cols])
        metrics = evaluate.evaluate(test[y], y_pred, score)
        clean[name] = {key: metrics[key] for key in CLEAN_METRICS} | {"fit_seconds": round(fit_seconds, 1)}
        detected[name] = y_pred != BENIGN
        print(f"{dataset} {name}: macro-F1 {metrics['macro_f1']:.4f}, DR {metrics['detection_rate']:.4f}, "
              f"FPR {metrics['fpr']:.5f}; fit {fit_seconds:.0f} s; {_compare_saved(dataset, name, test, y_pred)}",
              flush=True)

    sample, pool = select_flows(test, detected, n_flows)
    x0 = test.loc[sample, cols].astype(float)
    meta = test.loc[sample, [config.ID_COL, config.ATTACK_COL, y]]
    print(f"{dataset}: {len(sample):,} flow tấn công trong mẫu, chọn từ {pool:,} flow cả ba mô hình đều phát hiện",
          flush=True)
    if "a12" in parts:
        out.update(attack_models(dataset, models, clean, x0, meta[y].astype(str).to_numpy(), pool))
        frames = out.pop("adversarial")
        path = config.PROCESSED_DIR / f"adv_{dataset}.parquet"
        adversarial_table(frames, meta, y).to_parquet(path, index=False)
        print(f"→ {_show(path)}", flush=True)
    if "a13" in parts:
        out["defenses"], out["defense_changes"] = defend(dataset, train, test, cols, y, models[DEFENDED_MODEL],
                                                         clean[DEFENDED_MODEL], x0)
    return out


def select_flows(test: pd.DataFrame, detected: dict[str, np.ndarray], n: int) -> tuple[np.ndarray, int]:
    """(vị trí trong test của n flow tấn công mà mọi mô hình đều phát hiện đúng, chọn ngẫu nhiên đều và xếp theo
    thứ tự; số flow thoả điều kiện)."""
    pool = np.flatnonzero((test[config.LABEL_BIN].to_numpy() == 1) & np.logical_and.reduce(list(detected.values())))
    rng = np.random.default_rng(config.RANDOM_STATE)
    return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False)), len(pool)


def run_attack(method: str, oracle, x0: pd.DataFrame, eps: float, constraints: dict):
    if method == "random":
        return attacks.random_attack(oracle, x0, eps, constraints, n_tries=N_TRIES)
    return attacks.greedy_attack(oracle, x0, eps, constraints, **GREEDY)


def attack_models(dataset: str, models: dict, clean: dict, x0: pd.DataFrame, family: np.ndarray,
                  pool: int) -> dict:
    """A12: mọi mô hình × threat × cách tấn công × ε trên cùng mẫu x0."""
    recall, families, changes, adversarial = [], [], [], []
    for name, model in models.items():
        oracle = attacks.model_oracle(model)
        for threat in attacks.THREATS:
            constraints = attacks.load_constraints(threat)
            for method in METHODS:
                curve = []
                for eps in EPS_LIST:
                    start = time.perf_counter()
                    x_adv, evaded, queries = run_attack(method, oracle, x0, eps, constraints)
                    row = {"dataset": dataset, "model": name, "threat": threat, "attack": method, "eps": eps,
                           "n_flows": len(x0), "n_evaded": int(evaded.sum()), "recall": float(1 - evaded.mean()),
                           "queries_mean": float(queries.mean()),
                           "queries_evaded_median": float(np.median(queries[evaded])) if evaded.any() else np.nan,
                           "seconds": round(time.perf_counter() - start, 1),
                           "detection_rate_test": clean[name]["detection_rate"]}
                    curve.append(row)
                    if method == "greedy":
                        families.append(_by_family(row, family, evaded))
                        if name == DEFENDED_MODEL:
                            keys = {key: row[key] for key in ("dataset", "model", "threat", "eps")}
                            changes.append(_changes(keys, x0, x_adv, evaded))
                            adversarial.append((threat, eps, x_adv, evaded, queries,
                                                classifiers.predict_with_score(model, x_adv)))
                recall += curve
                _log_curve(dataset, name, threat, method, curve, clean[name], pool)
                print(f"{dataset} {name} {threat} {method}: Recall " +
                      ", ".join(f"{r['recall']:.3f}" for r in curve) + f" (ε = {', '.join(map(str, EPS_LIST))}); "
                      f"{sum(r['seconds'] for r in curve):.0f} s", flush=True)
    return {"recall": pd.DataFrame(recall), "families": pd.concat(families, ignore_index=True),
            "changes": pd.concat(changes, ignore_index=True), "adversarial": adversarial}


def adversarial_table(frames: list, meta: pd.DataFrame, y: str) -> pd.DataFrame:
    """File cho B12: mỗi (threat, ε, flow) một dòng, kèm 39 cột đặc trưng sau tấn công (giá trị thô)."""
    tables = []
    for threat, eps, x_adv, evaded, queries, (y_pred, score) in frames:
        if not np.array_equal(evaded, y_pred == BENIGN):
            raise RuntimeError("evaded phải trùng với dự đoán Benign của mô hình trên flow đã sửa")
        head = pd.DataFrame({
            config.ID_COL: meta[config.ID_COL].to_numpy(),
            config.ATTACK_COL: meta[config.ATTACK_COL].astype(str).to_numpy(),
            "y_true": meta[y].astype(str).to_numpy(), "threat": threat, "eps": eps, "evaded": evaded,
            "y_clf_pred": y_pred, "score": score, "queries": queries,
        }, index=x_adv.index)
        tables.append(pd.concat([head, x_adv], axis=1))
    return pd.concat(tables, ignore_index=True)


def _by_family(row: dict, family: np.ndarray, evaded: np.ndarray) -> pd.DataFrame:
    table = (pd.DataFrame({"family": family, "evaded": evaded}).groupby("family")["evaded"]
             .agg(n="size", n_evaded="sum").reset_index())
    table["evasion_rate"] = table["n_evaded"] / table["n"]
    for i, key in enumerate(("dataset", "model", "threat", "eps")):
        table.insert(i, key, row[key])
    return table


def _changes(keys: dict, x0: pd.DataFrame, x_adv: pd.DataFrame, evaded: np.ndarray) -> pd.DataFrame:
    """Các cột bị sửa ở flow đã né: tỉ lệ flow có cột đổi giá trị, trung vị trước và sau ở các flow đó. keys: các
    cột định danh đặt ở đầu bảng (bộ dữ liệu, mô hình, threat, ε...)."""
    before, after = x0[evaded], x_adv[evaded]
    rows = []
    for col in x0.columns:
        changed = (after[col] != before[col]).to_numpy()
        if changed.any():
            rows.append(keys | {"n_evaded": int(evaded.sum()), "column": col, "share_changed": float(changed.mean()),
                                "median_before": float(before[col][changed].median()),
                                "median_after": float(after[col][changed].median())})
    return pd.DataFrame(rows, columns=[*keys, "n_evaded", "column", "share_changed", "median_before",
                                       "median_after"])


def _log_curve(dataset: str, model: str, threat: str, method: str, curve: list[dict], clean: dict,
               pool: int) -> None:
    params = {"threat": threat, "attack": method, "eps": list(EPS_LIST), "n_flows": curve[0]["n_flows"],
              "pool": pool, "sample": "flow tấn công của test mà svm, rf, xgb đều phát hiện đúng",
              "imbalance": classifiers.DEFAULT_IMBALANCE}
    params |= {"n_tries": N_TRIES} if method == "random" else GREEDY
    metrics = {"recall": {f"{r['eps']:g}": r["recall"] for r in curve},
               "queries_mean": {f"{r['eps']:g}": r["queries_mean"] for r in curve},
               "seconds": round(sum(r["seconds"] for r in curve), 1)} | clean
    tracking.log_experiment("A", "A12", dataset, SCENARIO, model, params=params, metrics=metrics)


def defend(dataset: str, train: pd.DataFrame, test: pd.DataFrame, cols: list[str], y: str, baseline,
           baseline_clean: dict, x0: pd.DataFrame) -> pd.DataFrame:
    """A13: các cách phòng vệ cho DEFENDED_MODEL, đánh giá trên toàn bộ tập test và trên mẫu x0 bị tấn công."""
    make_model = functools.partial(classifiers.make_classifier, DEFENDED_MODEL)
    constraints = attacks.load_constraints(THREAT_TRAIN)

    def attack(model, X):
        return attacks.greedy_attack(attacks.model_oracle(model), X, EPS_TRAIN, constraints, **GREEDY)

    X, labels = train[cols], train[y]
    candidates = [{"defense": "baseline", "round": 0, "model": baseline, "columns": cols, "n_added": 0,
                   "fit_seconds": baseline_clean["fit_seconds"]}]
    adv = attacks.adversarial_training(make_model, X, labels, attack, rounds=ROUNDS, n_flows=N_TRAIN_FLOWS,
                                       initial_model=baseline, callback=_progress(dataset, "adversarial training"))
    noise = attacks.noise_augmentation(make_model, X, labels, [r["n_evaded"] for r in adv[1:]], EPS_TRAIN,
                                       constraints, initial_model=baseline, callback=_progress(dataset, "noise"))
    for defense, results in (("adversarial-training", adv), ("noise", noise)):
        candidates += [{"defense": defense, "round": r["round"], "model": r["model"], "columns": cols,
                        "n_added": r["n_added"], "n_attacked_train": r["n_attacked"], "n_evaded_train": r["n_evaded"],
                        "fit_seconds": round(r["fit_seconds"], 1)} for r in results[1:]]
    squeezed = squeeze_columns(cols)
    start = time.perf_counter()
    model = attacks.make_squeezed(make_model(), squeezed, SQUEEZE_BASE).fit(X, labels)
    candidates.append({"defense": "squeeze", "round": 0, "model": model, "columns": cols, "n_added": 0,
                       "fit_seconds": round(time.perf_counter() - start, 1), "squeezed": squeezed})
    excluded = [c for c in attacks.settable_columns(constraints) if c in cols]
    kept = [c for c in cols if c not in excluded]
    start = time.perf_counter()
    model = make_model().fit(train[kept], labels)
    candidates.append({"defense": "drop-settable", "round": 0, "model": model, "columns": kept, "n_added": 0,
                       "fit_seconds": round(time.perf_counter() - start, 1), "excluded": excluded})

    rows, changes = [], []
    for candidate in candidates:
        start = time.perf_counter()
        row, changed = evaluate_defense(dataset, candidate, test, y, x0)
        rows.append(row)
        changes.append(changed)
        _log_defense(dataset, candidate, row)
        print(f"{dataset} {row['defense']} {row['round']}: macro-F1 {row['macro_f1']:.4f}, FPR {row['fpr']:.5f}, "
              f"Recall stack ε 0.2 {row['recall_stack_0.2']:.3f}; {time.perf_counter() - start:.0f} s", flush=True)
    return pd.DataFrame(rows), pd.concat(changes, ignore_index=True)


def squeeze_columns(cols: list[str]) -> list[str]:
    """Cột feature squeezing: các cột độ lớn kẻ tấn công làm thay đổi (attacker_controllable, derived, NUM_PKTS_*)."""
    constraints = attacks.load_constraints()
    wanted = [*constraints["attacker_controllable"], *constraints["derived"], *attacks.SIZE_COLUMNS]
    return [c for c in wanted if c in cols]


def evaluate_defense(dataset: str, candidate: dict, test: pd.DataFrame, y: str,
                     x0: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """(một dòng của a13_defenses: thước đo trên toàn bộ tập test, Recall trên mẫu x0 khi chưa và dưới tấn công
    greedy; các cột bị sửa ở flow đã né, như a12_changes)."""
    model, columns = candidate["model"], candidate["columns"]
    y_pred, score = classifiers.predict_with_score(model, test[columns])
    metrics = evaluate.evaluate(test[y], y_pred, score)
    oracle = attacks.model_oracle(model, columns)
    detected, _ = oracle(x0)
    row = {key: candidate.get(key, 0) for key in ("defense", "round", "n_added", "n_attacked_train",
                                                  "n_evaded_train", "fit_seconds")}
    row = {"dataset": dataset} | row | {key: metrics[key] for key in CLEAN_METRICS}
    row["recall_clean"] = float(np.mean(detected))
    changes = []
    for threat in attacks.THREATS:
        constraints = attacks.load_constraints(threat)
        for eps in EPS_DEFENSE:
            x_adv, evaded, _ = attacks.greedy_attack(oracle, x0, eps, constraints, **GREEDY)
            row[f"recall_{threat}_{eps:g}"] = float(1 - evaded.mean())
            keys = {"dataset": dataset, "defense": row["defense"], "round": row["round"], "threat": threat, "eps": eps}
            changes.append(_changes(keys, x0, x_adv, evaded))
    return row, pd.concat(changes, ignore_index=True)


def _progress(dataset: str, name: str):
    def callback(result: dict) -> None:
        if result["round"]:
            print(f"{dataset} {name} vòng {result['round']}: {result['n_evaded']:,}/{result['n_attacked']:,} flow "
                  f"train né được, đã thêm {result['n_added']:,} dòng; fit {result['fit_seconds']:.0f} s", flush=True)
    return callback


def _log_defense(dataset: str, candidate: dict, row: dict) -> None:
    params = {"defense": candidate["defense"], "round": candidate["round"], "n_added": candidate["n_added"],
              "imbalance": classifiers.DEFAULT_IMBALANCE, "n_features": len(candidate["columns"])}
    if candidate["defense"] in ("adversarial-training", "noise"):
        params |= {"threat_train": THREAT_TRAIN, "eps_train": EPS_TRAIN, "n_train_flows": N_TRAIN_FLOWS}
    if candidate["defense"] == "squeeze":
        params |= {"squeezed": candidate["squeezed"], "base": SQUEEZE_BASE}
    if candidate["defense"] == "drop-settable":
        params["excluded"] = candidate["excluded"]
    metrics = {key: value for key, value in row.items() if key not in ("dataset", "defense", "round", "n_added")}
    tracking.log_experiment("A", "A13", dataset, SCENARIO, DEFENDED_MODEL, params=params, metrics=metrics)


def recapture(dataset: str) -> dict[str, pd.DataFrame]:
    """B12: các flow đã bị tấn công greedy nhắm XGBoost (adv_{bộ}.parquet, A12) đi qua từng bộ phát hiện bất thường.

    Mỗi bộ phát hiện train lại như make anomaly; flow gốc (trước khi bị sửa) là các dòng của tập test, nên tỉ lệ
    báo động trước tấn công lấy từ báo động trên tập test. Trả về {"recapture": mỗi (bộ phát hiện, threat, ε) một
    dòng, "recapture_families": thêm chiều họ tấn công}.
    """
    path = config.PROCESSED_DIR / f"adv_{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"chưa có {_show(path)}: chạy phần a12 trước (--parts a12 b12)")
    adv = pd.read_parquet(path)
    data = splits.load_scenario(dataset, SCENARIO)
    cal, test = data["cal"], data["test"].reset_index(drop=True)
    cols = preprocessing.feature_columns(data["train"])
    benign_train = data["train"].loc[data["train"][config.LABEL_BIN] == 0, cols]
    del data
    benign_test = test[config.LABEL_BIN].to_numpy() == 0
    original = pd.Index(test[config.ID_COL]).get_indexer(adv[config.ID_COL])     # vị trí flow gốc trong test
    if (original < 0).any():
        raise ValueError(f"{_show(path)} có flow không thuộc tập test {SCENARIO}")
    evaded = adv["evaded"].to_numpy(dtype=bool)
    family = adv["y_true"].astype(str).to_numpy()
    groups = adv.groupby(["threat", "eps"], sort=False).indices
    summary, families = [], []
    for name in DETECTORS:
        start = time.perf_counter()
        detector = anomaly.make_detector(name).fit(benign_train)
        cal_scores = anomaly.anomaly_score(detector, cal[cols])

        def alarm(X: pd.DataFrame) -> np.ndarray:
            return conformal.alert(conformal.conformal_pvalues(cal_scores, anomaly.anomaly_score(detector, X)), ALPHA)

        on_test = alarm(test[cols])
        after, before = alarm(adv[cols]), on_test[original]
        fpr = float(on_test[benign_test].mean())
        seconds = time.perf_counter() - start
        print(f"{dataset} {name}: FPR {fpr:.4f} trên Benign của test; "
              f"{_compare_saved(dataset, name, test, on_test.astype(int).astype(str))}; {seconds:.0f} s", flush=True)
        rows = []
        for (threat, eps), pos in groups.items():
            ev, caught, was = evaded[pos], after[pos], before[pos]
            rows.append({"dataset": dataset, "detector": name, "threat": threat, "eps": eps, "n_flows": len(pos),
                         "n_evaded": int(ev.sum()), "n_recaptured": int((ev & caught).sum()),
                         "recapture_rate": float(caught[ev].mean()) if ev.any() else np.nan,
                         "alert_before_evaded": float(was[ev].mean()) if ev.any() else np.nan,
                         "alert_after": float(caught.mean()), "alert_before": float(was.mean()),
                         "recall_clf": float(1 - ev.mean()), "recall_hybrid": float(1 - (ev & ~caught).mean()),
                         "fpr_test": fpr})
            by_family = (pd.DataFrame({"family": family[pos], "evaded": ev, "recaptured": ev & caught})
                         .groupby("family").agg(n_flows=("evaded", "size"), n_evaded=("evaded", "sum"),
                                                n_recaptured=("recaptured", "sum")).reset_index())
            families.append(by_family.assign(dataset=dataset, detector=name, threat=threat, eps=eps))
        _log_recapture(dataset, name, rows, seconds)
        summary += rows
    order = ["dataset", "detector", "threat", "eps", "family", "n_flows", "n_evaded", "n_recaptured"]
    return {"recapture": pd.DataFrame(summary), "recapture_families": pd.concat(families, ignore_index=True)[order]}


def _log_recapture(dataset: str, detector: str, rows: list[dict], seconds: float) -> None:
    def per_group(key: str) -> dict:
        return {f"{r['threat']} {r['eps']:g}": None if pd.isna(r[key]) else r[key] for r in rows}

    params = {"alpha": ALPHA, "hybrid_detector": detector == HYBRID_DETECTOR, "n_flows": rows[0]["n_flows"],
              "source": f"adv_{dataset}.parquet (A12: greedy nhắm {DEFENDED_MODEL})"}
    metrics = {"fpr_test": rows[0]["fpr_test"], "n_evaded": per_group("n_evaded"),
               "recapture_rate": per_group("recapture_rate"), "recall_hybrid": per_group("recall_hybrid"),
               "seconds": round(seconds, 1)}
    tracking.log_experiment("B", "B12", dataset, SCENARIO, detector, params=params, metrics=metrics)


def _compare_saved(dataset: str, model: str, test: pd.DataFrame, y_pred: np.ndarray) -> str:
    """So với dự đoán đã lưu: mô hình train lại phải đúng là mô hình đã đánh giá ở A6, A7 (make classify) hoặc B5
    (make anomaly; y_pred là báo động 0/1 dạng chuỗi)."""
    try:
        saved = tracking.load_preds(dataset, SCENARIO, model)
    except FileNotFoundError:
        return "chưa có dự đoán đã lưu để so"
    if not np.array_equal(saved[config.ID_COL].to_numpy(), test[config.ID_COL].to_numpy()):
        return "CẢNH BÁO: dự đoán đã lưu khác thứ tự dòng test"
    return f"khác dự đoán đã lưu ở {int((saved['y_pred'].astype(str).to_numpy() != y_pred).sum())} dòng"


def save_table(name: str, new: pd.DataFrame, dataset: str) -> None:
    path = config.METRICS_DIR / f"{name}.csv"
    if dataset != "all" and path.exists():                     # chạy một bộ: giữ kết quả của bộ kia
        old = pd.read_csv(path)
        new = pd.concat([old[old["dataset"] != dataset], new], ignore_index=True)
    new.to_csv(path, index=False)
    print(f"→ {_show(path)}")


def _show(path: Path) -> str:
    return str(path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS),
                        help="a12: tấn công, a13: phòng vệ, b12: bộ bất thường bắt lại flow đã né (mặc định cả ba)")
    parser.add_argument("--n-flows", type=int, default=N_ATTACK_FLOWS, help="số flow tấn công trong mẫu mỗi bộ")
    args = parser.parse_args()
    config.ensure_dirs()
    datasets = config.DATASETS if args.dataset == "all" else [args.dataset]
    outputs = [run(dataset, args.parts, args.n_flows) for dataset in datasets if {"a12", "a13"} & set(args.parts)]
    outputs += [recapture(dataset) for dataset in datasets if "b12" in args.parts]      # sau a12: flow vừa lưu
    for key, name in OUTPUTS.items():
        frames = [out[key] for out in outputs if key in out]
        if frames:
            save_table(name, pd.concat(frames, ignore_index=True), args.dataset)


if __name__ == "__main__":
    main()
