"""Bước 3 (A14): TabPFN so với XGBoost khi chỉ có ít flow để train, kịch bản S2.  Phụ trách: A

Chạy: python scripts/03_run_tabpfn.py [--dataset unsw] [--sizes 1000 3000 10000] [--test-rows 5000] [--repeats 5]
                                      [--tabpfn-repeats 1] [--n-estimators 2] [--check-estimators 8]
                                      [--check-size min] [--device auto]
      Qua make: make tabpfn
TabPFN (classifiers.make_classifier("tabpfn")) là transformer đã huấn luyện trước trên dữ liệu bảng tổng hợp:
"fit" chỉ ghi nhớ tập train, dự đoán là một lượt chạy mô hình trên tập train cùng các dòng cần dự đoán. Bản v2
được huấn luyện trước cho tối đa CONTEXT_ROWS = 10 nghìn dòng train.

Cấu hình theo máy (PROFILES; --device auto chọn "gpu" khi có GPU dùng được; mỗi tham số dòng lệnh ghi đè một mục):
                            cpu (lượt C6)          gpu
    cỡ train (--sizes)      1, 3, 10 nghìn         1, 3, 10, 50 nghìn
    tập test (--test-rows)  mẫu 5.000 dòng         cả tập test S2
    lượt ensemble           2                      4
    tập con cho TabPFN      1 (seed 42)            3 (seed 42–44)
    kiểm tra ensemble       8 lượt, cỡ nhỏ nhất    8 lượt (mặc định của thư viện tabpfn), cỡ lớn nhất
Profile gpu: chấm cả tập test nặng hơn mẫu 5.000 dòng khoảng 44 lần (UNSW) và 120 lần (CIC-2018), nên dùng 4 lượt
ensemble thay cho 8 và 3 tập con thay cho 5 để chạy trong vài giờ: ở lượt C6 (cỡ 1.000), 8 lượt chỉ chênh −0,002
(UNSW) và +0,005 (CIC-2018) macro-F1 so với 2 lượt. Bước kiểm tra chạy 8 lượt ở cỡ lớn nhất, nơi mỗi lượt nhìn một
tập con khác nên thêm lượt có thể có ích nhất (8 lượt × 10 nghìn dòng phủ khoảng 83% của 50 nghìn dòng, 4 lượt 59%).
Mỗi bộ dữ liệu:
  1. Tập test: cả tập test S2, hoặc mẫu phân tầng --test-rows dòng (mỗi họ ít nhất MIN_SHARE số dòng, họ ít dòng hơn
     giữ hết); dùng chung cho mọi mô hình.
  2. Mỗi cỡ n trong --sizes: tập train con phân tầng n dòng của train S2 theo cùng quy tắc (mỗi họ ít nhất
     n × MIN_SHARE dòng; với n = 10 nghìn chính là classifiers.training_rows(train, "tabpfn")). TabPFN và XGBoost
     (tham số A6) train trên cùng tập con. XGBoost chạy trên --repeats tập con (seed 42, 43, ...) để thấy kết quả
     dao động bao nhiêu theo tập con được chọn; TabPFN chạy trên --tabpfn-repeats tập con đầu.
     n lớn hơn CONTEXT_ROWS: mỗi lượt ensemble của TabPFN nhìn một tập con CONTEXT_ROWS dòng khác nhau của n dòng đó
     (lấy phân tầng theo cùng quy tắc, mỗi lượt một seed; truyền qua SUBSAMPLE_SAMPLES của tabpfn), nên phần lớn n
     dòng được dùng mà mỗi lượt vẫn trong giới hạn huấn luyện trước. XGBoost train trên cả n dòng.
  3. Mốc: XGBoost train trên toàn bộ train S2 như make classify.
  4. Kiểm tra số lượt ensemble: ở cỡ nhỏ nhất hoặc lớn nhất (--check-size, seed 42), train thêm TabPFN với
     --check-estimators lượt để xem số lượt của lượt chạy chính làm TabPFN kém đi bao nhiêu. Ở cỡ lớn hơn
     CONTEXT_ROWS, các lượt đầu nhìn đúng các tập con của lượt chạy chính.
  Mọi mô hình chấm trên cùng tập test: macro-F1, DR, FPR, PR-AUC, FPR khi giữ DR ≥ 95%, thời gian fit, dự đoán.
Kết quả (ghi lại sau mỗi lần train, nên dừng giữa chừng vẫn giữ được phần đã chạy):
  - results/metrics/a14_tabpfn-vs-xgb.csv: mỗi dòng một (bộ, mô hình, cỡ train, seed); seed trống là mốc; với
    TabPFN có thêm số lượt ensemble (n_estimators) và số dòng mỗi lượt nhìn thấy (context_rows); device là nơi chạy;
    data_key là dấu vân tay của dữ liệu và cách lấy mẫu (hàm data_key);
  - results/metrics/a14_by-family.csv: precision, recall, F1 của từng họ;
  - results/metrics/a14_estimators.csv: TabPFN ở cỡ của bước kiểm tra, với số lượt ensemble của lượt chạy chính và
    của bước kiểm tra;
  - nhật ký task A14 trong results/logs/experiments_A.csv, mỗi lần train một dòng.
Không lưu dự đoán: results/preds chỉ chứa dự đoán trên cả tập test (hệ lai đọc).
Chạy tiếp: lượt trước bị ngắt thì chạy lại cùng lệnh; các lần train đã ghi với cùng data_key và cùng số lượt
ensemble được dùng lại, không train lại (previous_results). Lượt trước đã xong (có cả bước kiểm tra) thì chạy lại từ
đầu.

Thời gian dự đoán của TabPFN tăng theo n × (n + số dòng cần dự đoán) × số cột × n_estimators. Profile cpu trên
Google Colab (12 nhân ảo, không GPU): khoảng 36 phút UNSW, 33 phút CIC-2018. Profile gpu chấm cả tập test (219 nghìn
dòng UNSW, 611 nghìn dòng CIC-2018) nên phụ thuộc nhiều vào loại GPU: ước lượng 2–3 giờ cả hai bộ trên L4, khoảng
một giờ trên A100 (mỗi lần train in thời gian dự đoán). Dự đoán chạy theo khúc --chunk-rows dòng, hết bộ nhớ GPU thì
tự chia khúc nhỏ đi một nửa và chạy lại.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, evaluate, preprocessing, splits, tracking  # noqa: E402
from src.models import classifiers  # noqa: E402

SCENARIO = "S2"
CONTEXT_ROWS = classifiers.MAX_TRAIN_ROWS["tabpfn"]   # TabPFN v2: tối đa 10 nghìn dòng train mỗi lượt ensemble
MIN_SHARE = 0.1                  # mỗi họ ít nhất chừng này phần của mẫu (họ ít dòng hơn giữ hết)
REPEATS = 5                      # số tập con mỗi cỡ cho XGBoost: seed RANDOM_STATE, RANDOM_STATE + 1, ...
MODELS = ("tabpfn", "xgb")
REFERENCE = "xgb"                # mốc: train trên toàn bộ train S2
PROFILES = {
    # chunk_rows: predict_with_score của TabPFN; mỗi khúc chạy lại cả tập train nên khúc nhỏ giữ RAM, bộ nhớ GPU
    "cpu": {"sizes": (1_000, 3_000, 10_000), "test_rows": 5_000,
            "n_estimators": classifiers.TABPFN_PARAMS["n_estimators"], "tabpfn_repeats": 1, "check_estimators": 8,
            "check_size": "min", "chunk_rows": 10_000},
    "gpu": {"sizes": (1_000, 3_000, 10_000, 50_000), "test_rows": 0, "n_estimators": 4, "tabpfn_repeats": 3,
            "check_estimators": 8, "check_size": "max", "chunk_rows": 50_000},
}
MIN_CHUNK_ROWS = 1_000           # hết bộ nhớ GPU với khúc nhỏ hơn thì dừng hẳn
METRICS = ("macro_f1", "detection_rate", "fpr", "pr_auc", "fpr_at_dr95", "fit_seconds", "predict_seconds")
OUTPUTS = {"summary": "a14_tabpfn-vs-xgb", "families": "a14_by-family", "estimators": "a14_estimators"}


def stratified(df: pd.DataFrame, n: int, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Mẫu phân tầng n dòng theo họ (data.sample_stratified): họ có không quá n × MIN_SHARE dòng giữ hết, họ lớn
    hơn được ít nhất chừng ấy dòng, phần còn lại chia theo tỉ lệ số dòng. n = 0 hoặc n ≥ số dòng: trả về df."""
    if n <= 0 or n >= len(df):
        return df
    return data.sample_stratified(df, n, by=config.LABEL_FAMILY, seed=seed, min_per_class=int(n * MIN_SHARE))


def context_subsets(train: pd.DataFrame, n_estimators: int, seed: int) -> list[np.ndarray]:
    """Vị trí dòng (trong train) của tập con mỗi lượt ensemble khi train dài hơn CONTEXT_ROWS: n_estimators tập con
    phân tầng CONTEXT_ROWS dòng, lượt thứ i lấy với seed seed × 1000 + i."""
    positions = train.reset_index(drop=True)
    return [stratified(positions, CONTEXT_ROWS, seed * 1000 + i).index.to_numpy() for i in range(n_estimators)]


def tabpfn_params(train: pd.DataFrame, n_estimators: int, seed: int, device: str, machine: str) -> tuple[dict, dict]:
    """(tham số cho make_classifier("tabpfn"), tham số ghi nhật ký) của một lần train TabPFN."""
    params = {"n_estimators": n_estimators, "device": device}
    logged = {"n_estimators": n_estimators, "context_rows": min(len(train), CONTEXT_ROWS), "device": machine}
    if len(train) > CONTEXT_ROWS:
        params["inference_config"] = {"SUBSAMPLE_SAMPLES": context_subsets(train, n_estimators, seed)}
        logged["context_seeds"] = f"{seed * 1000}..{seed * 1000 + n_estimators - 1}"
    return params, logged


def fit_score(name: str, train: pd.DataFrame, test: pd.DataFrame, cols: list[str], params: dict | None = None,
              chunk_rows: int = classifiers.PREDICT_CHUNK_ROWS) -> dict:
    """Train make_classifier(name, params=params) trên train, chấm trên test: dict của evaluate.evaluate thêm thời
    gian fit, dự đoán (giây)."""
    y = config.LABEL_FAMILY
    model = classifiers.make_classifier(name, params=params)
    start = time.perf_counter()
    model.fit(train[cols], train[y])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    y_pred, score = predict_chunked(model, test[cols], chunk_rows)
    predict_seconds = time.perf_counter() - start
    metrics = evaluate.evaluate(test[y], y_pred, score)
    metrics.update(fit_seconds=round(fit_seconds, 2), predict_seconds=round(predict_seconds, 2))
    return metrics


def predict_chunked(model, X: pd.DataFrame, chunk_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """classifiers.predict_with_score theo khúc chunk_rows dòng; hết bộ nhớ GPU thì chia khúc nhỏ đi một nửa rồi chạy
    lại từ đầu (dừng hẳn khi khúc dưới MIN_CHUNK_ROWS)."""
    while True:
        try:
            return classifiers.predict_with_score(model, X, chunk_rows=chunk_rows)
        except Exception as error:
            if not _is_gpu_oom(error) or chunk_rows // 2 < MIN_CHUNK_ROWS:
                raise
            chunk_rows //= 2
            _empty_gpu_cache()
            print(f"    hết bộ nhớ GPU: chạy lại phần dự đoán với khúc {chunk_rows:,} dòng", flush=True)


def _is_gpu_oom(error: Exception) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _empty_gpu_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_device(spec: str) -> tuple[str, str]:
    """(device cho TabPFN, mô tả máy) theo --device: auto là GPU nếu có CUDA, không thì CPU."""
    import torch

    from src.models.anomaly import torch_device

    device = str(torch_device(spec))
    if device.startswith("cuda"):
        return device, f"GPU {torch.cuda.get_device_name(torch.device(device))}"
    return device, "CPU"


def plan(sizes: list[int], repeats: int, tabpfn_repeats: int) -> list[tuple[int, int, str]]:
    """Các lần train (cỡ, seed, mô hình) theo thứ tự chạy: cỡ nhỏ trước; TabPFN ở tabpfn_repeats seed đầu."""
    seeds = range(config.RANDOM_STATE, config.RANDOM_STATE + max(repeats, tabpfn_repeats))
    return [(n, seed, name) for n in sizes for seed in seeds for name in MODELS
            if seed < config.RANDOM_STATE + (tabpfn_repeats if name == "tabpfn" else repeats)]


def data_key(train: pd.DataFrame, test: pd.DataFrame) -> str:
    """Dấu vân tay của một lượt chạy: row_id của train S2 và của tập test, cùng các hằng số quyết định tập con và mô
    hình (MIN_SHARE, CONTEXT_ROWS, tham số XGBoost và TabPFN). Cùng dấu thì một (mô hình, cỡ, seed) cho cùng kết quả."""
    digest = hashlib.sha1(repr((MIN_SHARE, CONTEXT_ROWS, classifiers.XGB_PARAMS, classifiers.TABPFN_PARAMS)).encode())
    for part in (train, test):
        digest.update(np.sort(part[config.ID_COL].to_numpy()).tobytes())
    return digest.hexdigest()[:12]


def _run_key(model: str, n_train, seed) -> tuple:
    return model, int(n_train), None if pd.isna(seed) else int(seed)


def previous_results(dataset: str, key: str, settings: dict, planned: list[tuple], check_rows: int) -> dict:
    """Các lần train đã ghi của lượt trước bị ngắt (cùng bộ, cùng data_key, TabPFN cùng số lượt ensemble): dict
    (mô hình, cỡ train, seed) → (dòng của bảng tóm tắt, các dòng của bảng theo họ). planned: các khoá đó của lượt
    này; check_rows: cỡ train của bước kiểm tra. Lượt trước đã xong (có mọi lần train của planned và bước kiểm tra)
    hoặc bảng chưa có cột data_key (bảng của bản script cũ): dict rỗng, tức chạy lại từ đầu."""
    paths = {name: config.METRICS_DIR / f"{file}.csv" for name, file in OUTPUTS.items()}
    if not (paths["summary"].exists() and paths["families"].exists()):
        return {}
    summary, families = pd.read_csv(paths["summary"]), pd.read_csv(paths["families"])
    if "data_key" not in summary or "data_key" not in families:
        return {}
    summary = summary[(summary["dataset"] == dataset) & (summary["data_key"] == key)
                      & ((summary["model"] != "tabpfn") | (summary["n_estimators"] == settings["n_estimators"]))]
    by_run: dict[tuple, list] = {}
    for row in families[(families["dataset"] == dataset) & (families["data_key"] == key)].to_dict("records"):
        run_key = _run_key(row["model"], row["n_train"], row["seed"])
        by_run.setdefault(run_key, []).append({**row, "n_train": run_key[1], "seed": run_key[2]})
    done = {}
    for row in summary.to_dict("records"):
        run_key = _run_key(row["model"], row["n_train"], row["seed"])
        if run_key in by_run:                     # bị ngắt giữa lúc ghi hai bảng: thiếu bảng theo họ thì train lại
            done[run_key] = ({**row, "n_train": run_key[1], "seed": run_key[2]}, by_run[run_key])
    if set(planned) <= set(done) and _check_done(paths["estimators"], dataset, key, settings, check_rows):
        return {}
    return done


def _check_done(path: Path, dataset: str, key: str, settings: dict, check_rows: int) -> bool:
    """Bảng a14_estimators.csv đã có kết quả bước kiểm tra số lượt ensemble của cấu hình này chưa (không có bước
    kiểm tra thì coi như có)."""
    check = settings["check_estimators"]
    if not check:
        return True
    if not path.exists():
        return False
    est = pd.read_csv(path)
    return "data_key" in est and bool(((est["dataset"] == dataset) & (est["data_key"] == key)
                                       & (est["n_train"] == check_rows) & (est["n_estimators"] == check)).any())


def run(dataset: str, settings: dict, device: str, machine: str) -> None:
    parts = splits.load_scenario(dataset, SCENARIO)
    train, test = parts["train"], parts["test"]
    del parts                                     # tập cal không dùng ở bước này
    y = config.LABEL_FAMILY
    cols = preprocessing.feature_columns(train)
    test_sub = stratified(test, settings["test_rows"])
    key = data_key(train, test_sub)
    print(f"{dataset} {SCENARIO}: chấm trên {len(test_sub):,} / {len(test):,} dòng test, "
          f"{test_sub[y].value_counts().to_dict()}; TabPFN chạy trên {machine}", flush=True)
    runs = [*plan(settings["sizes"], settings["repeats"], settings["tabpfn_repeats"]), (len(train), None, REFERENCE)]
    planned = [(name, min(n, len(train)), seed) for n, seed, name in runs]      # (mô hình, cỡ train, seed)
    check_n = (max if settings["check_size"] == "max" else min)(settings["sizes"])
    done = previous_results(dataset, key, settings, planned, min(check_n, len(train)))
    if done:
        print(f"  chạy tiếp lượt trước bị ngắt: dùng lại {len(done)} lần train đã ghi (cùng dữ liệu, cùng cấu hình)",
              flush=True)

    def train_tabpfn(train_sub: pd.DataFrame, seed: int, n_estimators: int) -> tuple[dict, dict]:
        params, logged = tabpfn_params(train_sub, n_estimators, seed, device, machine)
        return fit_score("tabpfn", train_sub, test_sub, cols, params, settings["chunk_rows"]), logged

    summary, families = [], []
    for (n, seed, name), run_key in zip(runs, planned):
        label = f"  {name:>6} n = {run_key[1]:>7,} " + ("toàn bộ train" if seed is None else f"seed {seed}")
        if run_key in done:
            row, family_rows = done[run_key]
            summary.append(row)
            families += family_rows
            print(f"{label}: đã có từ lượt trước, dùng lại (macro-F1 {row['macro_f1']:.4f})", flush=True)
            continue
        train_sub = train if seed is None else stratified(train, n, seed)
        if name == "tabpfn":
            metrics, extra = train_tabpfn(train_sub, seed, settings["n_estimators"])
        else:
            metrics, extra = fit_score(name, train_sub, test_sub, cols), {"device": "CPU"}
        params = {**(classifiers.XGB_PARAMS if name == "xgb" else {}), **extra, "n_train": len(train_sub),
                  "seed": seed, "test_rows": len(test_sub), "min_share": MIN_SHARE,
                  "train_counts": train_sub[y].value_counts().to_dict()}
        tracking.log_experiment("A", "A14", dataset, SCENARIO, name, params=params, metrics=metrics)
        ids = {"dataset": dataset, "model": name, "n_train": len(train_sub), "seed": seed}
        summary.append({**ids, "n_estimators": extra.get("n_estimators"), "context_rows": extra.get("context_rows"),
                        "device": extra["device"], "n_test": len(test_sub), **{m: metrics[m] for m in METRICS},
                        "data_key": key})
        families += [{**ids, "family": family, **{k: v[k] for k in ("precision", "recall", "f1", "support")},
                      "data_key": key} for family, v in metrics["per_class"].items()]
        save_table(OUTPUTS["summary"], pd.DataFrame(summary), dataset)
        save_table(OUTPUTS["families"], pd.DataFrame(families), dataset)
        print(f"{label}: " + _brief(metrics), flush=True)
    save_table(OUTPUTS["summary"], pd.DataFrame(summary), dataset)       # chỉ giữ các lần train của lượt này
    save_table(OUTPUTS["families"], pd.DataFrame(families), dataset)

    check = settings["check_estimators"]
    if check:
        main = settings["n_estimators"]
        train_sub = stratified(train, check_n)
        metrics, params = train_tabpfn(train_sub, config.RANDOM_STATE, check)
        tracking.log_experiment("A", "A14", dataset, SCENARIO, "tabpfn", metrics=metrics, params={
            **params, "n_train": len(train_sub), "seed": config.RANDOM_STATE, "test_rows": len(test_sub),
            "min_share": MIN_SHARE, "train_counts": train_sub[y].value_counts().to_dict()})
        first = next(row for row in summary if row["model"] == "tabpfn" and row["n_train"] == len(train_sub)
                     and row["seed"] == config.RANDOM_STATE)
        checked = {**first, "n_estimators": main}, {**first, "n_estimators": check,
                                                       **{m: metrics[m] for m in METRICS}}
        save_table(OUTPUTS["estimators"], pd.DataFrame(checked), dataset)
        print(f"  tabpfn n = {len(train_sub):>7,}, n_estimators = {check}: " + _brief(metrics), flush=True)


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
    parser.add_argument("--device", default="auto", help="auto (GPU nếu có), cpu hoặc cuda")
    parser.add_argument("--profile", choices=["auto", *PROFILES], default="auto",
                        help="auto: gpu nếu TabPFN chạy trên GPU, không thì cpu")
    parser.add_argument("--sizes", nargs="+", type=int, metavar="N",
                        help="số dòng train của tập con (lớn hơn 10.000 thì mỗi lượt ensemble nhìn 10.000 dòng)")
    parser.add_argument("--test-rows", type=int, help="số dòng của tập test con; 0 là cả tập")
    parser.add_argument("--repeats", type=int, help="số tập con mỗi cỡ cho XGBoost (mặc định 5)")
    parser.add_argument("--tabpfn-repeats", type=int, help="số tập con mỗi cỡ cho TabPFN")
    parser.add_argument("--n-estimators", type=int, help="số lượt ensemble của TabPFN trong lượt chạy chính")
    parser.add_argument("--check-estimators", type=int, help="n_estimators của TabPFN ở bước kiểm tra; 0 là bỏ qua")
    parser.add_argument("--check-size", choices=["min", "max"], help="bước kiểm tra ở cỡ nhỏ nhất hay lớn nhất")
    parser.add_argument("--chunk-rows", type=int, help="số dòng test mỗi lượt dự đoán của TabPFN")
    args = parser.parse_args()
    device, machine = resolve_device(args.device)
    profile = args.profile if args.profile != "auto" else "gpu" if device.startswith("cuda") else "cpu"
    settings = {**PROFILES[profile], "repeats": REPEATS}
    for key in ("sizes", "test_rows", "repeats", "tabpfn_repeats", "n_estimators", "check_estimators", "check_size",
                "chunk_rows"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    settings["sizes"] = sorted(settings["sizes"])
    if not all(n > 0 for n in settings["sizes"]):
        parser.error("--sizes phải là số dương")
    if settings["repeats"] < 1 or not 1 <= settings["tabpfn_repeats"] <= settings["repeats"]:
        parser.error("cần 1 ≤ --tabpfn-repeats ≤ --repeats")
    if settings["n_estimators"] < 1 or settings["chunk_rows"] < MIN_CHUNK_ROWS:
        parser.error(f"cần --n-estimators ≥ 1, --chunk-rows ≥ {MIN_CHUNK_ROWS:,}")
    print(f"Profile {profile}: " + ", ".join(f"{k} = {v}" for k, v in settings.items()), flush=True)
    config.ensure_dirs()
    start = time.perf_counter()
    for dataset in (config.DATASETS if args.dataset == "all" else [args.dataset]):
        run(dataset, settings, device, machine)
    for name in OUTPUTS.values():
        path = config.METRICS_DIR / f"{name}.csv"
        print(f"→ {path.relative_to(config.ROOT) if path.is_relative_to(config.ROOT) else path}")
    print(f"Xong sau {(time.perf_counter() - start) / 60:.0f} phút")


if __name__ == "__main__":
    main()
