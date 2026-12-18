"""Bước 3 (A8): tune bộ phân loại tốt nhất ở S2 bằng Optuna, rồi đánh giá một lần trên tập test.  Phụ trách: A

Chạy: python scripts/03_tune_classifier.py [--dataset unsw] [--model xgb] [--trials 40]
      Qua make: make tune
Mỗi bộ dữ liệu:
  1. classifiers.tune trên tập train S2: Optuna, Stratified 5-fold, tối ưu macro-F1; lượt thử đầu tiên là
     tham số mặc định (A6) để làm mốc. Một lượt thử là 5 lần fit; trên toàn bộ train (UNSW 415 nghìn dòng,
     CIC-2018 134 nghìn dòng) mỗi lượt mất nhiều phút, nên tune trên mẫu phân tầng TUNE_MAX_ROWS dòng (quy
     tắc như tập con của SVM, KNN ở 03_run_classifiers.py: họ nhỏ giữ hết, nên tỉ lệ Benign trong mẫu thấp
     hơn trong train). Tập test không tham gia chọn tham số.
  2. Train lại với tham số tốt nhất trên TOÀN BỘ tập train S2, dự đoán tập test S2.
Kết quả:
  - dự đoán results/preds/{bộ}_S2_<mô hình>-tuned.parquet: không ghi đè dự đoán của cấu hình mặc định mà hệ
    lai (B7) đọc;
  - một dòng nhật ký task A8 trong results/logs/experiments_A.csv: params có tham số tốt nhất ("tuned"),
    metrics có thước đo trên test cùng macro-F1 kiểm định chéo của tham số tốt nhất (cv_macro_f1) và của
    tham số mặc định (cv_macro_f1_default);
  - bảng mọi lượt thử results/logs/a8_trials-{bộ}.csv.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna  # noqa: E402

from src import config, data, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIO = "S2"                 # kịch bản dùng để so sánh và chọn bộ phân loại (A02 mục 2)
N_TRIALS = 40                   # số lượt thử mặc định của mỗi bộ
TUNE_MAX_ROWS = 60_000          # tune trên mẫu phân tầng chừng này dòng nếu tập train lớn hơn
TUNE_MIN_PER_CLASS = 1_000      # họ có không quá chừng này dòng giữ hết, họ lớn hơn được ít nhất chừng này


def progress(start: float):
    """Callback in một dòng sau mỗi lượt thử."""
    def callback(study, trial):
        value = "dừng sớm" if trial.state == optuna.trial.TrialState.PRUNED else f"macro-F1 CV = {trial.value:.4f}"
        print(f"  lượt {trial.number:>2}: {value}; tốt nhất {study.best_value:.4f}; "
              f"{(time.perf_counter() - start) / 60:.0f} phút", flush=True)
    return callback


def run(dataset: str, model_name: str, n_trials: int) -> None:
    parts = splits.load_scenario(dataset, SCENARIO)
    train, test = parts["train"], parts["test"]
    del parts                                     # tập cal không dùng ở bước này
    y = config.LABEL_FAMILY
    cols = preprocessing.feature_columns(train)
    tune_on = train
    if len(train) > TUNE_MAX_ROWS:
        tune_on = data.sample_stratified(train, TUNE_MAX_ROWS, by=y, min_per_class=TUNE_MIN_PER_CLASS)
    print(f"{dataset} {SCENARIO} {model_name}: tune trên {len(tune_on):,} / {len(train):,} dòng train, "
          f"{n_trials} lượt thử × {classifiers.TUNE_SPLITS} fold", flush=True)

    start = time.perf_counter()
    study = classifiers.tune(model_name, tune_on[cols], tune_on[y], n_trials=n_trials,
                             callbacks=[progress(start)])
    tune_seconds = time.perf_counter() - start
    trials = study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs"))
    trials["duration"] = trials["duration"].dt.total_seconds().round(1)
    trials.to_csv(config.LOGS_DIR / f"a8_trials-{dataset}.csv", index=False, float_format="%.6g")

    best = study.best_params
    model = classifiers.make_classifier(model_name, params=best)
    start = time.perf_counter()
    model.fit(train[cols], train[y])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    predict_seconds = time.perf_counter() - start

    tracking.save_preds(dataset, SCENARIO, f"{model_name}-tuned", test[config.ID_COL], test[y], y_pred, score)
    metrics = evaluate.evaluate(test[y], y_pred, score)
    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    metrics.update(cv_macro_f1=study.best_value, cv_macro_f1_default=study.trials[0].value,
                   best_trial=study.best_trial.number, n_trials=len(study.trials), n_pruned=n_pruned,
                   tune_seconds=round(tune_seconds, 1), fit_seconds=round(fit_seconds, 1),
                   predict_seconds=round(predict_seconds, 1))
    params = {"imbalance": classifiers.DEFAULT_IMBALANCE, "tuned": best, "n_tune_rows": len(tune_on),
              "n_train": len(train), "cv_folds": classifiers.TUNE_SPLITS}
    tracking.log_experiment("A", "A8", dataset, SCENARIO, model_name, params=params, metrics=metrics)
    print(f"{dataset} {SCENARIO} {model_name}: macro-F1 CV {study.trials[0].value:.4f} (mặc định) → "
          f"{study.best_value:.4f} (lượt {study.best_trial.number}); trên test {metrics['macro_f1']:.4f}; "
          f"tune {tune_seconds / 60:.0f} phút", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--model", choices=classifiers.TUNABLE_MODELS, default="xgb")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help=f"số lượt thử mỗi bộ (mặc định {N_TRIALS})")
    args = parser.parse_args()
    config.ensure_dirs()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        run(dataset, args.model, args.trials)


if __name__ == "__main__":
    main()
