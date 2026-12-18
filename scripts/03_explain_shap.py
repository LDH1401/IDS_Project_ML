"""Bước 3 (A9): giá trị SHAP của bộ phân loại tốt nhất ở S1 và S4, cho notebook A03.  Phụ trách: A

Chạy: python scripts/03_explain_shap.py [--dataset unsw] [--scenarios S1 S4]
      Qua make: make shap
Mỗi (bộ, kịch bản):
  1. Train XGBoost như make classify: make_classifier("xgb") với cấu hình mặc định (không xử lý mất cân bằng,
     tham số của A6), trên toàn bộ tập train; nhãn là họ tấn công, riêng S4 là nhãn nhị phân
     (classifiers.target_col). XGBoost đứng đầu ở S1 cả hai bộ (A02 mục 1). Không lưu mô hình.
     S4: train trên bộ này, test trên toàn bộ bộ kia (splits.load_scenario).
  2. Dự đoán toàn bộ tập test, ghi một dòng nhật ký task A9 với các thước đo của evaluate. Ở S1 các thước đo
     phải trùng dòng A6 của XGBoost: mô hình train lại đúng là mô hình đã đánh giá.
  3. Lấy mẫu phân tầng SHAP_ROWS dòng test theo họ tấn công (data.sample_stratified: họ có không quá
     SHAP_MIN_PER_CLASS dòng giữ hết, họ lớn hơn được ít nhất chừng ấy dòng), tính SHAP (explain.shap_values)
     và lưu results/shap/{bộ}_{kịch bản}_xgb.npz (không lên Git) cùng row_id, label_family, label_bin, dự đoán
     và attack_score của từng dòng (explain.save_shap).
  4. Riêng S4: giải thích thêm SHAP_ROWS dòng lấy mẫu như trên từ chính tập train (mạng mà mô hình học), lưu
     {bộ}_S4-train_xgb.npz. Cùng một mô hình trên hai mạng: khác biệt giữa hai tệp chỉ do dữ liệu. S4 không
     có tập test cùng mạng (train là toàn bộ bộ dữ liệu), nên mẫu này là dữ liệu mô hình đã thấy lúc train.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, explain, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIOS = ("S1", "S4")
MODEL = "xgb"                   # tốt nhất ở S1 cả hai bộ theo macro-F1 (A02 mục 1)
SHAP_ROWS = 10_000              # số dòng test được giải thích ở mỗi (bộ, kịch bản)
SHAP_MIN_PER_CLASS = 500        # họ có không quá chừng này dòng giữ hết, họ lớn hơn được ít nhất chừng này
OWN_SUFFIX = "-train"           # S4: SHAP trên tập train lưu dưới tên kịch bản S4-train


def run(dataset: str, scenario: str) -> None:
    parts = splits.load_scenario(dataset, scenario)
    train, test = parts["train"], parts["test"]
    del parts                                   # tập cal không dùng ở bước này
    y = classifiers.target_col(scenario)
    cols = preprocessing.feature_columns(train)

    model = classifiers.make_classifier(MODEL)
    start = time.perf_counter()
    model.fit(train[cols], train[y])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    predict_seconds = time.perf_counter() - start
    metrics = evaluate.evaluate(test[y], y_pred, score)

    position = test.reset_index(drop=True)
    sample = _sample(position)
    start = time.perf_counter()
    path = _explain(model, sample[cols], sample, y_pred[sample.index], score[sample.index], dataset, scenario)
    shap_seconds = time.perf_counter() - start
    if scenario == "S4":
        own = _sample(train)
        own_pred, own_score = classifiers.predict_with_score(model, own[cols])
        _explain(model, own[cols], own, own_pred, own_score, dataset, scenario + OWN_SUFFIX)

    metrics.update(fit_seconds=round(fit_seconds, 1), predict_seconds=round(predict_seconds, 1),
                   shap_seconds=round(shap_seconds, 1))
    params = {"imbalance": classifiers.DEFAULT_IMBALANCE, "target": y, "n_train": len(train),
              "n_shap": len(sample), "shap_min_per_class": SHAP_MIN_PER_CLASS}
    tracking.log_experiment("A", "A9", dataset, scenario, MODEL, params=params, metrics=metrics)
    print(f"{dataset} {scenario} {MODEL}: macro-F1 {metrics['macro_f1']:.4f} trên {len(test):,} dòng test; "
          f"SHAP {len(sample):,} dòng → {path.name}; fit {fit_seconds:.0f} s, SHAP {shap_seconds:.0f} s", flush=True)


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    return data.sample_stratified(df, SHAP_ROWS, by=config.LABEL_FAMILY, min_per_class=SHAP_MIN_PER_CLASS)


def _explain(model, X, rows, y_pred, score, dataset: str, scenario: str):
    """SHAP của X, lưu cùng row_id, nhãn của rows và dự đoán, attack_score (cùng thứ tự dòng)."""
    meta = pd.DataFrame({
        config.ID_COL: rows[config.ID_COL].to_numpy(),
        config.LABEL_FAMILY: rows[config.LABEL_FAMILY].astype(str).to_numpy(),
        config.LABEL_BIN: rows[config.LABEL_BIN].to_numpy(),
        "y_pred": y_pred,
        "score": score,
    })
    return explain.save_shap(explain.shap_values(model, X), meta, dataset, scenario, MODEL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    args = parser.parse_args()
    config.ensure_dirs()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        for scenario in args.scenarios:
            run(dataset, scenario)


if __name__ == "__main__":
    main()
