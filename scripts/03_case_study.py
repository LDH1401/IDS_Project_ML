"""Bước 3 (A11): case study các flow tấn công bị bỏ sót, XGBoost ở S2.  Phụ trách: A

Chạy: python scripts/03_case_study.py [--dataset unsw] [--k 10]
      Qua make: make cases
Kịch bản S2: kết quả trong cùng mạng khi không còn bản trùng lặp (S1 bị bản trùng làm đẹp, A02 ý 4). Mỗi bộ:
  1. Train XGBoost như make classify (cấu hình mặc định, nhãn họ tấn công) trên toàn bộ tập train, dự đoán
     toàn bộ tập test. In mức chênh với dự đoán đã lưu của make classify (results/preds/) nếu có: phải bằng 0,
     tức mô hình train lại đúng là mô hình đã đánh giá ở A6, A7.
  2. Tổng hợp các ca bỏ sót (nhãn thật là tấn công, dự đoán Benign) theo họ: số ca, số ca rất tự tin
     (attack_score < CONFIDENT), số ca có attack_score ≥ 0,5 (mô hình nghiêng về tấn công nhưng xác suất chia
     cho nhiều họ nên Benign vẫn cao nhất), tỉ lệ ca có "bản sao Benign" (flow giống hệt ở cả 39 cột mang nhãn
     Benign trong tập train, explain.identical_counts), so với tỉ lệ đó ở các ca phát hiện đúng. Thêm DR, FPR
     khi báo động theo attack_score > 0,5 thay cho lớp có xác suất cao nhất.
     → results/metrics/a11_misses-by-family.csv, a11_rules.csv
  3. Họ bị bỏ sót nhiều nhất: so ca bỏ sót, ca phát hiện đúng của họ đó và Benign ở tập test theo giao thức,
     cổng đích, MIN_TTL → results/metrics/a11_profile.csv
  4. Chọn K ca bỏ sót tự tin nhất, lần lượt theo họ (explain.worst_misses, balanced=True), tính SHAP và lưu
     results/shap/{bộ}_S2-misses_xgb.npz (không lên Git) cùng row_id, tên tấn công gốc, nhãn, dự đoán, xác
     suất, số bản sao trong train. Bảng các ca: results/metrics/a11_cases.csv, kèm các cột kéo mạnh nhất theo
     SHAP của log(P(họ thật) / P(Benign)) (explain.contrast_shap): vì sao Benign thắng họ thật. Waterfall vẽ
     trong notebook A03.
  5. Ghi một dòng nhật ký task A11.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, evaluate, explain, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIO = "S2"
MODEL = "xgb"                   # tốt nhất ở S2 cả hai bộ (A02 mục 1, sau A7); A9, A10 giải thích mô hình này
K = 10                          # số ca mỗi bộ
CONFIDENT = 0.01                # ca bỏ sót "rất tự tin": attack_score dưới mức này
SHAP_SUFFIX = "-misses"         # SHAP của các ca lưu dưới tên kịch bản S2-misses
PROFILE_TOP = 3                 # a11_profile: số cổng, giá trị MIN_TTL phổ biến nhất được liệt kê
CASE_COLUMNS = ["PROTOCOL", "L4_DST_PORT", "L7_PROTO", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
                "FLOW_DURATION_MILLISECONDS", "MIN_TTL", "MAX_TTL", "TCP_FLAGS", "MIN_IP_PKT_LEN",
                "TCP_WIN_MAX_IN"]           # a11_cases: các cột thô in kèm mỗi ca
SHAP_TOP = 3                    # a11_cases: số cột kéo mạnh nhất về mỗi phía in kèm mỗi ca

BENIGN = config.BENIGN
ALL = "tất cả"                  # dòng tổng của a11_misses-by-family


def run(dataset: str, k: int) -> dict[str, pd.DataFrame]:
    parts = splits.load_scenario(dataset, SCENARIO)
    train, test = parts["train"], parts["test"].reset_index(drop=True)
    del parts                                   # tập cal không dùng ở bước này
    y = config.LABEL_FAMILY
    cols = preprocessing.feature_columns(train)

    model = classifiers.make_classifier(MODEL)
    start = time.perf_counter()
    model.fit(train[cols], train[y])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    predict_seconds = time.perf_counter() - start
    _compare_saved(dataset, test, y_pred, score)

    y_true = test[y].astype(str).to_numpy()
    attack = y_true != BENIGN
    missed = attack & (y_pred == BENIGN)
    twins = explain.identical_counts(train, test[attack], cols, by=y)
    has_benign_twin = pd.Series(False, index=test.index)
    has_benign_twin[attack] = twins.get(BENIGN, pd.Series(0, index=twins.index)).to_numpy() > 0

    families = _families(dataset, y_true, missed, score, has_benign_twin.to_numpy())
    rules = _rules(dataset, y_true, y_pred, score)
    worst_family = families[families["family"] != ALL].sort_values("missed", ascending=False)["family"].iloc[0]
    profile = _profile(dataset, test, y_true, missed, worst_family)

    position = explain.worst_misses(y_true, y_pred, score, k=k, balanced=True)
    cases = test.iloc[position]
    proba = pd.DataFrame(model.predict_proba(cases[cols]), columns=[str(c) for c in model.classes_])
    case_twins = explain.identical_counts(train, cases, cols, by=y)
    attack_proba = proba.drop(columns=BENIGN)
    meta = pd.DataFrame({
        config.ID_COL: cases[config.ID_COL].to_numpy(),
        config.ATTACK_COL: cases[config.ATTACK_COL].astype(str).to_numpy(),
        y: y_true[position],
        "y_pred": y_pred[position],
        "score": score[position],
        "p_benign": proba[BENIGN].to_numpy(),
        "top_attack": attack_proba.idxmax(axis=1).to_numpy(),
        "p_top_attack": attack_proba.max(axis=1).to_numpy(),
        "twins_benign": case_twins.get(BENIGN, pd.Series(0, index=cases.index)).to_numpy(),
        "twins_attack": case_twins.drop(columns=BENIGN, errors="ignore").sum(axis=1).to_numpy(),
    })
    start = time.perf_counter()
    expl = explain.shap_values(model, cases[cols])
    shap_seconds = time.perf_counter() - start
    path = explain.save_shap(expl, meta, dataset, SCENARIO + SHAP_SUFFIX, MODEL)
    table = _cases(dataset, meta, cases, explain.contrast_shap(expl, meta[y]))

    total = families[families["family"] == ALL].iloc[0]
    metrics = evaluate.evaluate(y_true, y_pred, score)
    by_rule = rules.set_index("rule")
    metrics = {key: metrics[key] for key in ("n_samples", "n_attack", "n_benign", "macro_f1", "detection_rate",
                                             "fpr", "pr_auc")}
    metrics.update(missed=int(total["missed"]), missed_confident=int(total["missed_confident"]),
                   missed_score_over_half=int(total["missed_score_over_half"]),
                   benign_twin_missed=float(total["benign_twin_missed"]),
                   benign_twin_detected=float(total["benign_twin_detected"]),
                   detection_rate_score_half=float(by_rule.loc["score > 0.5", "detection_rate"]),
                   fpr_score_half=float(by_rule.loc["score > 0.5", "fpr"]),
                   cases=meta[config.ATTACK_COL].tolist(), fit_seconds=round(fit_seconds, 1),
                   predict_seconds=round(predict_seconds, 1), shap_seconds=round(shap_seconds, 1))
    params = {"imbalance": classifiers.DEFAULT_IMBALANCE, "target": y, "n_train": len(train), "k": k,
              "balanced": True, "confident": CONFIDENT}
    tracking.log_experiment("A", "A11", dataset, SCENARIO, MODEL, params=params, metrics=metrics)
    print(f"{dataset} {SCENARIO} {MODEL}: bỏ sót {int(total['missed']):,}/{int(total['n_attack']):,} flow tấn công, "
          f"{int(total['missed_confident'])} ca score < {CONFIDENT}, "
          f"{total['benign_twin_missed']:.1%} có bản sao Benign trong train; {len(meta)} ca → {path.name}; "
          f"fit {fit_seconds:.0f} s", flush=True)
    return {"families": families, "rules": rules, "profile": profile, "cases": table}


def _compare_saved(dataset: str, test: pd.DataFrame, y_pred, score) -> None:
    try:
        saved = tracking.load_preds(dataset, SCENARIO, MODEL)
    except FileNotFoundError:
        print(f"{dataset}: chưa có dự đoán đã lưu của make classify, bỏ qua bước so", flush=True)
        return
    same_rows = np.array_equal(saved[config.ID_COL].to_numpy(), test[config.ID_COL].to_numpy())
    if not same_rows:
        print(f"{dataset}: CẢNH BÁO dự đoán đã lưu khác thứ tự dòng test", flush=True)
        return
    print(f"{dataset}: so với dự đoán đã lưu: nhãn khác {int((saved['y_pred'].to_numpy() != y_pred).sum())} dòng, "
          f"attack_score chênh tối đa {np.abs(saved['score'].to_numpy() - score).max():.2g}", flush=True)


def _families(dataset: str, y_true, missed, score, has_benign_twin) -> pd.DataFrame:
    """Mỗi họ tấn công một dòng, thêm dòng ALL cho mọi flow tấn công."""
    attack = y_true != BENIGN
    rows = []
    for family in [*sorted(set(y_true[attack])), ALL]:
        member = attack if family == ALL else y_true == family
        miss, hit = member & missed, member & ~missed
        rows.append({
            "dataset": dataset, "family": family, "n_attack": int(member.sum()), "missed": int(miss.sum()),
            "miss_rate": float(miss.sum() / member.sum()),
            "missed_confident": int((miss & (score < CONFIDENT)).sum()),
            "missed_score_over_half": int((miss & (score >= 0.5)).sum()),
            "median_score_missed": float(np.median(score[miss])) if miss.any() else np.nan,
            "min_score_missed": float(score[miss].min()) if miss.any() else np.nan,
            "benign_twin_missed": float(has_benign_twin[miss].mean()) if miss.any() else np.nan,
            "benign_twin_detected": float(has_benign_twin[hit].mean()) if hit.any() else np.nan,
        })
    return pd.DataFrame(rows)


def _rules(dataset: str, y_true, y_pred, score) -> pd.DataFrame:
    """DR, FPR khi báo động theo lớp có xác suất cao nhất (mặc định) và theo attack_score > 0,5."""
    attack = y_true != BENIGN
    rows = []
    for rule, alert in (("argmax", y_pred != BENIGN), ("score > 0.5", score > 0.5)):
        rows.append({"dataset": dataset, "rule": rule, "detection_rate": float(alert[attack].mean()),
                     "fpr": float(alert[~attack].mean()), "alerts": int(alert.sum())})
    return pd.DataFrame(rows)


def _profile(dataset: str, test: pd.DataFrame, y_true, missed, family: str) -> pd.DataFrame:
    """Ca bỏ sót, ca phát hiện đúng của family và Benign ở tập test: tỉ lệ TCP/UDP, cổng đích và MIN_TTL
    phổ biến nhất."""
    groups = {"bỏ sót": (y_true == family) & missed, "phát hiện đúng": (y_true == family) & ~missed,
              "benign": y_true == BENIGN}
    rows = []
    for group, mask in groups.items():
        part = test[mask]
        protocol = part["PROTOCOL"].value_counts(normalize=True)
        rows.append({"dataset": dataset, "family": family, "group": group, "n": len(part),
                     "tcp": float(protocol.get(6, 0.0)), "udp": float(protocol.get(17, 0.0)),
                     "top_ports": _top(part["L4_DST_PORT"]), "top_min_ttl": _top(part["MIN_TTL"])})
    return pd.DataFrame(rows)


def _top(values: pd.Series) -> str:
    share = values.value_counts(normalize=True).head(PROFILE_TOP)
    return ", ".join(f"{value:g} ({p:.0%})" for value, p in share.items())


def _cases(dataset: str, meta: pd.DataFrame, cases: pd.DataFrame, pair) -> pd.DataFrame:
    """meta + cột thô CASE_COLUMNS + giá trị nền, f(x) = log(P(họ thật) / P(Benign)) và SHAP_TOP cột kéo mạnh
    nhất về phía Benign, về phía họ thật (pair: contrast_shap theo nhãn thật)."""
    table = meta.copy()
    table.insert(0, "dataset", dataset)
    table.insert(1, "case", range(1, len(meta) + 1))
    for column in CASE_COLUMNS:
        table[column] = cases[column].to_numpy()
    values = np.asarray(pair.values)
    table["base"] = np.asarray(pair.base_values, dtype=float)
    table["fx"] = table["base"] + values.sum(axis=1)
    names = np.asarray(pair.feature_names)
    table["toward_benign"] = ["; ".join(f"{names[j]} {values[i, j]:+.2f}" for j in np.argsort(values[i])[:SHAP_TOP])
                              for i in range(len(values))]
    table["toward_family"] = ["; ".join(f"{names[j]} {values[i, j]:+.2f}" for j in np.argsort(-values[i])[:SHAP_TOP])
                              for i in range(len(values))]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--k", type=int, default=K, help="số ca mỗi bộ")
    args = parser.parse_args()
    config.ensure_dirs()
    outputs = [run(dataset, args.k) for dataset in (config.DATASETS if args.dataset == "all" else [args.dataset])]
    names = {"families": "a11_misses-by-family", "rules": "a11_rules", "profile": "a11_profile", "cases": "a11_cases"}
    for key, name in names.items():
        path = config.METRICS_DIR / f"{name}.csv"
        new = pd.concat([out[key] for out in outputs], ignore_index=True)
        if args.dataset != "all" and path.exists():             # chạy một bộ: giữ kết quả của bộ kia
            old = pd.read_csv(path)
            new = pd.concat([old[old["dataset"] != args.dataset], new], ignore_index=True)
        new.to_csv(path, index=False)
        print(f"→ {path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path}")


if __name__ == "__main__":
    main()
