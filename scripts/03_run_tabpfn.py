"""Bước 3 (A14): TabPFN so với XGBoost khi chỉ có ít flow để train (≤ 10 nghìn), kịch bản S2.  Phụ trách: A

Chạy: python scripts/03_run_tabpfn.py [--dataset unsw] [--sizes 1000 3000 10000] [--test-rows 5000] [--repeats 5]
                                      [--check-estimators 8]
      Qua make: make tabpfn
TabPFN (classifiers.make_classifier("tabpfn")) là transformer đã huấn luyện trước trên dữ liệu bảng tổng hợp:
"fit" chỉ ghi nhớ tập train, dự đoán là một lượt chạy mô hình trên tập train cùng các dòng cần dự đoán. Bản v2
nhận tối đa 10 nghìn dòng train. Mỗi bộ dữ liệu:
  1. Tập test con: mẫu phân tầng TEST_ROWS dòng của test S2, mỗi họ ít nhất MIN_SHARE số dòng (họ ít dòng hơn giữ
     hết), dùng chung cho mọi mô hình. Không chấm trên cả tập test vì TabPFN trên CPU quá chậm (xem cuối).
  2. Mỗi cỡ n trong SIZES: tập train con phân tầng n dòng của train S2 theo cùng quy tắc (mỗi họ ít nhất
     n × MIN_SHARE dòng; với n = 10 nghìn chính là classifiers.training_rows(train, "tabpfn")). TabPFN và XGBoost
     (tham số A6) train trên cùng tập con. XGBoost chạy thêm trên REPEATS − 1 tập con khác (seed khác) để thấy kết
     quả dao động bao nhiêu theo tập con được chọn; TabPFN chỉ chạy tập con đầu tiên (seed 42) vì quá chậm.
  3. Mốc: XGBoost train trên toàn bộ train S2 như make classify.
  4. Kiểm tra số lượt ensemble: TabPFN dùng classifiers.TABPFN_PARAMS (n_estimators = 2) cho kịp chạy trên CPU,
     ít hơn mặc định 8 của thư viện; ở cỡ nhỏ nhất, train thêm TabPFN với CHECK_ESTIMATORS lượt để xem cách chọn
     này làm TabPFN kém đi bao nhiêu.
  Mọi mô hình chấm trên cùng tập test con: macro-F1, DR, FPR, PR-AUC, FPR khi giữ DR ≥ 95%, thời gian fit, dự đoán.
Kết quả (ghi lại sau mỗi lần train, nên dừng giữa chừng vẫn giữ được phần đã chạy):
  - results/metrics/a14_tabpfn-vs-xgb.csv: mỗi dòng một (bộ, mô hình, cỡ train, seed); seed trống là mốc;
  - results/metrics/a14_by-family.csv: precision, recall, F1 của từng họ;
  - results/metrics/a14_estimators.csv: TabPFN ở cỡ nhỏ nhất với n_estimators của TABPFN_PARAMS và CHECK_ESTIMATORS;
  - nhật ký task A14 trong results/logs/experiments_A.csv, mỗi lần train một dòng.
Không lưu dự đoán: results/preds chỉ chứa dự đoán trên cả tập test (hệ lai đọc).

Thời gian dự đoán của TabPFN tăng theo n × (n + số dòng cần dự đoán) × số cột × n_estimators. Máy không có GPU
(Core i5-7200U, 2 nhân): 120 phút cả hai bộ, trong đó 75 phút cho TabPFN ở n = 10 nghìn; RAM đỉnh 2,7 GB.
Có GPU (ví dụ Kaggle) thì chấm được trên cả tập test: --test-rows 0.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIO = "S2"
SIZES = (1_000, 3_000, 10_000)   # số dòng train; 10 nghìn là giới hạn của TabPFN v2 (classifiers.MAX_TRAIN_ROWS)
TEST_ROWS = 5_000                # số dòng của tập test con; 0 là cả tập test
MIN_SHARE = 0.1                  # mỗi họ ít nhất chừng này phần của mẫu (họ ít dòng hơn giữ hết)
REPEATS = 5                      # số tập con mỗi cỡ cho XGBoost: seed RANDOM_STATE, RANDOM_STATE + 1, ...
MODELS = ("tabpfn", "xgb")
REFERENCE = "xgb"                # mốc: train trên toàn bộ train S2
# predict_with_score: mỗi khúc TabPFN chạy lại cả tập train, nên khúc nhỏ để giữ RAM (GPU) trong giới hạn
CHUNK_ROWS = {"tabpfn": 10_000}
CHECK_ESTIMATORS = 8             # mặc định của thư viện tabpfn; 0 là bỏ bước kiểm tra
METRICS = ("macro_f1", "detection_rate", "fpr", "pr_auc", "fpr_at_dr95", "fit_seconds", "predict_seconds")
OUTPUTS = {"summary": "a14_tabpfn-vs-xgb", "families": "a14_by-family", "estimators": "a14_estimators"}


def stratified(df: pd.DataFrame, n: int, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Mẫu phân tầng n dòng theo họ (data.sample_stratified): họ có không quá n × MIN_SHARE dòng giữ hết, họ lớn
    hơn được ít nhất chừng ấy dòng, phần còn lại chia theo tỉ lệ số dòng. n = 0 hoặc n ≥ số dòng: trả về df."""
    if n <= 0 or n >= len(df):
        return df
    return data.sample_stratified(df, n, by=config.LABEL_FAMILY, seed=seed, min_per_class=int(n * MIN_SHARE))


def fit_score(name: str, train: pd.DataFrame, test: pd.DataFrame, cols: list[str], params: dict | None = None) -> dict:
    """Train make_classifier(name, params=params) trên train, chấm trên test: dict của evaluate.evaluate thêm thời
    gian fit, dự đoán (giây)."""
    y = config.LABEL_FAMILY
    model = classifiers.make_classifier(name, params=params)
    start = time.perf_counter()
    model.fit(train[cols], train[y])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred, score = classifiers.predict_with_score(
        model, test[cols], chunk_rows=CHUNK_ROWS.get(name, classifiers.PREDICT_CHUNK_ROWS))
    predict_seconds = time.perf_counter() - start
    metrics = evaluate.evaluate(test[y], y_pred, score)
    metrics.update(fit_seconds=round(fit_seconds, 2), predict_seconds=round(predict_seconds, 2))
    return metrics


def plan(sizes: list[int], repeats: int) -> list[tuple[int, int, str]]:
    """Các lần train (cỡ, seed, mô hình) theo thứ tự chạy: cỡ nhỏ trước; TabPFN chỉ ở seed đầu tiên."""
    seeds = range(config.RANDOM_STATE, config.RANDOM_STATE + repeats)
    return [(n, seed, name) for n in sizes for seed in seeds for name in MODELS
            if name != "tabpfn" or seed == config.RANDOM_STATE]


def run(dataset: str, sizes: list[int], test_rows: int, repeats: int, check_estimators: int) -> None:
    parts = splits.load_scenario(dataset, SCENARIO)
    train, test = parts["train"], parts["test"]
    del parts                                     # tập cal không dùng ở bước này
    y = config.LABEL_FAMILY
    cols = preprocessing.feature_columns(train)
    test_sub = stratified(test, test_rows)
    print(f"{dataset} {SCENARIO}: chấm trên {len(test_sub):,} / {len(test):,} dòng test, "
          f"{test_sub[y].value_counts().to_dict()}", flush=True)

    summary, families = [], []
    for n, seed, name in [*plan(sizes, repeats), (len(train), None, REFERENCE)]:
        train_sub = train if seed is None else stratified(train, n, seed)
        metrics = fit_score(name, train_sub, test_sub, cols)
        params = {**(classifiers.TABPFN_PARAMS if name == "tabpfn" else classifiers.XGB_PARAMS),
                  "n_train": len(train_sub), "seed": seed, "test_rows": len(test_sub), "min_share": MIN_SHARE,
                  "train_counts": train_sub[y].value_counts().to_dict()}
        tracking.log_experiment("A", "A14", dataset, SCENARIO, name, params=params, metrics=metrics)
        key = {"dataset": dataset, "model": name, "n_train": len(train_sub), "seed": seed}
        summary.append({**key, "n_test": len(test_sub), **{m: metrics[m] for m in METRICS}})
        families += [{**key, "family": family, **{k: v[k] for k in ("precision", "recall", "f1", "support")}}
                     for family, v in metrics["per_class"].items()]
        save_table(OUTPUTS["summary"], pd.DataFrame(summary), dataset)
        save_table(OUTPUTS["families"], pd.DataFrame(families), dataset)
        print(f"  {name:>6} n = {len(train_sub):>7,} " + ("toàn bộ train" if seed is None else f"seed {seed}")
              + ": " + _brief(metrics), flush=True)

    if check_estimators:
        n, main = sizes[0], classifiers.TABPFN_PARAMS["n_estimators"]
        train_sub = stratified(train, n)
        params = {"n_estimators": check_estimators}
        metrics = fit_score("tabpfn", train_sub, test_sub, cols, params=params)
        tracking.log_experiment("A", "A14", dataset, SCENARIO, "tabpfn", metrics=metrics, params={
            **params, "n_train": len(train_sub), "seed": config.RANDOM_STATE, "test_rows": len(test_sub),
            "min_share": MIN_SHARE, "train_counts": train_sub[y].value_counts().to_dict()})
        first = next(row for row in summary if row["model"] == "tabpfn" and row["n_train"] == len(train_sub))
        checked = {**first, "n_estimators": main}, {**first, "n_estimators": check_estimators,
                                                       **{m: metrics[m] for m in METRICS}}
        save_table(OUTPUTS["estimators"], pd.DataFrame(checked), dataset)
        print(f"  tabpfn n = {len(train_sub):>7,}, n_estimators = {check_estimators}: " + _brief(metrics), flush=True)


def _brief(metrics: dict) -> str:
    return (f"macro-F1 {metrics['macro_f1']:.4f}, DR {metrics['detection_rate']:.4f}, FPR {metrics['fpr']:.4f}; "
            f"fit {metrics['fit_seconds']:.0f} s, dự đoán {metrics['predict_seconds']:.0f} s")


def save_table(name: str, new: pd.DataFrame, dataset: str) -> None:
    """Ghi bảng của một bộ, giữ nguyên các dòng của bộ khác đã có trong file."""
    path = config.METRICS_DIR / f"{name}.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["dataset"] != dataset], new], ignore_index=True)
    order = [d for d in config.DATASETS if d in set(new["dataset"])]
    new = new.sort_values("dataset", key=lambda s: s.map(order.index), kind="stable")
    new.to_csv(path, index=False, float_format="%.6g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES), metavar="N",
                        help=f"số dòng train của tập con (tối đa {classifiers.MAX_TRAIN_ROWS['tabpfn']:,})")
    parser.add_argument("--test-rows", type=int, default=TEST_ROWS, help="số dòng của tập test con; 0 là cả tập")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="số tập con mỗi cỡ cho XGBoost")
    parser.add_argument("--check-estimators", type=int, default=CHECK_ESTIMATORS,
                        help="n_estimators của TabPFN ở bước kiểm tra (cỡ nhỏ nhất); 0 là bỏ qua")
    args = parser.parse_args()
    if not all(0 < n <= classifiers.MAX_TRAIN_ROWS["tabpfn"] for n in args.sizes):
        parser.error(f"--sizes phải trong khoảng 1..{classifiers.MAX_TRAIN_ROWS['tabpfn']:,}")
    if args.repeats < 1:
        parser.error("--repeats phải ≥ 1")
    config.ensure_dirs()
    start = time.perf_counter()
    for dataset in (config.DATASETS if args.dataset == "all" else [args.dataset]):
        run(dataset, sorted(args.sizes), args.test_rows, args.repeats, args.check_estimators)
    for name in OUTPUTS.values():
        path = config.METRICS_DIR / f"{name}.csv"
        print(f"→ {path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path}")
    print(f"Xong sau {(time.perf_counter() - start) / 60:.0f} phút")


if __name__ == "__main__":
    main()
