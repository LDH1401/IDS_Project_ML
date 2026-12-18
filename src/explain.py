"""Giải thích mô hình và phân tích lỗi: SHAP, loại bỏ shortcut, case study.  Phụ trách: A (A9–A11)

shap được import bên trong hàm để module nhẹ khi chưa cần.

SHAP (A9), xem scripts/03_explain_shap.py:
    expl = shap_values(model, X)            # model: Pipeline đã fit từ classifiers.make_classifier
    attack = attack_shap(expl)              # một giá trị mỗi (dòng, cột), dương là đẩy về phía tấn công
    importance(attack)                      # trung bình |SHAP| của từng cột
    save_shap(expl, meta, "unsw", "S1", "xgb");  expl, meta = load_shap("unsw", "S1", "xgb")
Loại bỏ shortcut (A10), xem scripts/03_shortcut_ablation.py:
    table = shortcut_ablation(train, {"S4": test}, target="label_bin", shap_rows=2_000, repeats=5)
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data, evaluate, preprocessing
from src.models import classifiers

SHAP_MAX_ROWS = 50_000      # shap_values: số dòng tối đa mỗi lần gọi (bộ nhớ: dòng × cột sau one-hot × số lớp)


def shap_values(model, X: pd.DataFrame, max_samples: int = SHAP_MAX_ROWS):
    """Giá trị SHAP của mô hình cây (TreeExplainer), theo từng cột gốc của X.  (A9)

    model: Pipeline ĐÃ fit từ classifiers.make_classifier, mô hình cây (dt, rf, xgb). X: DataFrame các cột
    đặc trưng gốc, ví dụ test[feature_columns(test)], không quá max_samples dòng: lấy mẫu trước khi gọi (ví
    dụ data.sample_stratified) để biết dòng nào được giải thích.

    Trả về shap.Explanation, dòng theo thứ tự của X:
    - X đi qua phần tiền xử lý của model (classifiers.preprocessor) rồi mới vào TreeExplainer. Cột one-hot
      của PROTOCOL, L7_PROTO được cộng lại thành cột gốc (SHAP cộng được: tổng là đóng góp của cả cột), nên
      feature_names đúng là các cột của X, cùng thứ tự; data là giá trị gốc của X.
    - Đơn vị là đầu ra thô của mô hình: với XGBoost là điểm trước softmax hoặc sigmoid (log-odds), với cây
      của sklearn là xác suất. base_values + tổng values theo cột = đầu ra đó.
    - Một đầu ra (XGBoost nhị phân, ví dụ nhãn label_bin ở S4): values có dạng (dòng, cột), là đóng góp vào
      log-odds của lớp classes_[1] (tấn công); output_names là None. Nhiều đầu ra: values có dạng
      (dòng, cột, lớp), output_names là các lớp theo thứ tự classes_, đổi sang chuỗi.
    Đổi về một giá trị mỗi (dòng, cột) theo hướng "là tấn công": attack_shap.
    """
    shap = _shap()
    if len(X) > max_samples:
        raise ValueError(f"X có {len(X)} dòng, nhiều hơn max_samples={max_samples}: lấy mẫu trước, "
                         "ví dụ bằng data.sample_stratified")
    Z = classifiers.preprocessor(model).transform(X)
    step = model[-1]
    estimator = getattr(step, "estimator_", step)       # xgb, nb nằm trong LabelEncodedClassifier
    raw = shap.TreeExplainer(estimator)(Z)
    to_source = _onehot_to_source(list(Z.columns), list(X.columns))
    values = np.asarray(raw.values)
    values = np.einsum("np,pf->nf", values, to_source) if values.ndim == 2 else \
        np.einsum("npk,pf->nfk", values, to_source)
    return shap.Explanation(values=values, base_values=np.asarray(raw.base_values),
                            data=X.to_numpy(dtype=float), feature_names=list(X.columns),
                            output_names=None if values.ndim == 2 else [str(c) for c in step.classes_])


def attack_shap(expl):
    """SHAP theo hướng "là tấn công": một giá trị mỗi (dòng, cột), dương là đẩy về phía tấn công.  (A9)

    - Một đầu ra (XGBoost nhị phân): giữ nguyên, đó là đóng góp vào log-odds của lớp tấn công.
    - Nhiều đầu ra: SHAP của lớp Benign, đổi dấu; base_values + tổng values = −(đầu ra của lớp Benign).
      Với cây của sklearn (đầu ra là xác suất) đó là đóng góp vào attack_score = 1 − P(Benign). Với XGBoost
      nhiều lớp (S1, S2) đó là đóng góp làm điểm thô của Benign giảm: P(Benign) còn phụ thuộc điểm thô của
      các họ tấn công, nên đây là hướng "là tấn công" khi điểm các họ kia giữ nguyên, không cộng ra đúng
      attack_score.
    Lớp Benign: "benign" (nhãn label_family) hoặc "0" (nhãn label_bin).
    """
    values = np.asarray(expl.values)
    if values.ndim == 2:
        return expl
    names = list(expl.output_names)
    benign = next((name for name in (config.BENIGN, "0") if name in names), None)
    if benign is None:
        raise ValueError(f"Không có lớp Benign trong output_names {names}")
    i = names.index(benign)
    return _shap().Explanation(values=-values[:, :, i], base_values=-np.asarray(expl.base_values)[:, i],
                               data=expl.data, feature_names=expl.feature_names)


def importance(expl) -> pd.Series | pd.DataFrame:
    """Trung bình |SHAP| của từng cột trên mọi dòng, xếp giảm dần.  (A9)

    Một đầu ra: Series theo cột. Nhiều đầu ra: DataFrame cột × lớp, xếp theo tổng các lớp.
    """
    mean_abs = np.abs(np.asarray(expl.values)).mean(axis=0)
    if mean_abs.ndim == 1:
        return pd.Series(mean_abs, index=expl.feature_names, name="mean_abs_shap").sort_values(ascending=False)
    table = pd.DataFrame(mean_abs, index=expl.feature_names, columns=expl.output_names)
    return table.loc[table.sum(axis=1).sort_values(ascending=False).index]


def plot_beeswarm(expl, ax, max_display: int = 12, color_bar: bool = True, order: list[str] | None = None,
                  xlabel: str = "SHAP theo hướng tấn công (log-odds)"):
    """Beeswarm của Explanation hai chiều (ví dụ attack_shap) trên ax, nhãn tiếng Việt.  (A9)

    Mỗi điểm là một dòng; trục ngang là SHAP, màu là giá trị đặc trưng (theo phân vị trong cột). Các cột
    categorical trong features.yaml (PROTOCOL, L7_PROTO) tô xám vì giá trị là mã, không có thứ tự lớn nhỏ.
    Thứ tự cột từ trên xuống: order (tên cột, các cột không có trong order xếp sau), mặc định theo trung bình
    |SHAP| giảm dần; truyền cùng order cho hai hình để so từng hàng. Các cột ngoài max_display - 1 cột đầu
    gộp thành một hàng cuối.
    """
    shap = _shap()
    names = list(expl.feature_names)
    ranked = list(importance(expl).index)
    if order is not None:
        unknown = [c for c in order if c not in names]
        if unknown:
            raise ValueError(f"order có cột không có trong Explanation: {unknown}")
        ranked = list(order) + [c for c in ranked if c not in order]
    data = np.array(expl.data, dtype=float, copy=True)
    for column in config.load_yaml("features")["categorical"]:
        if column in expl.feature_names:
            data[:, expl.feature_names.index(column)] = np.nan
    show = shap.Explanation(values=np.asarray(expl.values), base_values=expl.base_values, data=data,
                            feature_names=names)
    label = "Giá trị đặc trưng"
    with warnings.catch_warnings():         # cột tô xám toàn NaN: numpy cảnh báo khi shap tính phân vị
        warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
        shap.plots.beeswarm(show, max_display=max_display, order=np.array([names.index(c) for c in ranked]),
                            ax=ax, show=False, plot_size=None, color_bar=color_bar, color_bar_label=label)
    ax.set_yticklabels([_vi_tick(t.get_text()) for t in ax.get_yticklabels()])
    ax.set_xlabel(xlabel)
    for other in ax.figure.axes:
        if other is not ax and other.get_ylabel() == label:
            other.set_yticks(other.get_yticks(), ["Thấp", "Cao"])
    return ax


def _shap():
    """import shap, bỏ cảnh báo của tqdm khi chạy trong notebook không có ipywidgets."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "IProgress not found")
        import shap
    return shap


def _vi_tick(text: str) -> str:
    """'Sum of 28 other features' → '28 đặc trưng còn lại'"""
    words = text.split()
    if text.startswith("Sum of ") and text.endswith(" other features") and len(words) == 5:
        return f"{words[2]} đặc trưng còn lại"
    return text


def shap_path(dataset: str, scenario: str, model: str) -> Path:
    """results/shap/{bộ}_{kịch bản}_{mô hình}.npz"""
    config.check_dataset(dataset)
    for part in (scenario, model):
        config.check_name_part(part)
    return config.SHAP_DIR / f"{dataset}_{scenario}_{model}.npz"


def save_shap(expl, meta: pd.DataFrame, dataset: str, scenario: str, model: str) -> Path:
    """Lưu Explanation của shap_values cùng meta: mỗi dòng được giải thích một dòng, cùng thứ tự (ví dụ
    row_id, nhãn, dự đoán, attack_score). Cột chữ được lưu dạng chuỗi. Đọc lại bằng load_shap."""
    if len(meta) != len(expl.values):
        raise ValueError(f"meta có {len(meta)} dòng, Explanation có {len(expl.values)} dòng")
    path = shap_path(dataset, scenario, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {f"meta__{c}": meta[c].to_numpy() if pd.api.types.is_numeric_dtype(meta[c])
               else meta[c].astype(str).to_numpy(dtype=str) for c in meta.columns}
    np.savez_compressed(path, values=np.asarray(expl.values, dtype=np.float32),
                        base_values=np.asarray(expl.base_values, dtype=np.float64),
                        data=np.asarray(expl.data, dtype=np.float64),
                        feature_names=np.asarray(expl.feature_names, dtype=str),
                        output_names=np.asarray(expl.output_names or [], dtype=str), **columns)
    return path


def load_shap(dataset: str, scenario: str, model: str):
    """(shap.Explanation, meta) đã lưu bằng save_shap. values ở dạng float32."""
    shap = _shap()
    with np.load(shap_path(dataset, scenario, model), allow_pickle=False) as f:
        meta = pd.DataFrame({key.removeprefix("meta__"): f[key] for key in f.files if key.startswith("meta__")})
        output_names = [str(n) for n in f["output_names"]] or None
        expl = shap.Explanation(values=f["values"], base_values=f["base_values"], data=f["data"],
                                feature_names=[str(n) for n in f["feature_names"]], output_names=output_names)
    return expl, meta


def _onehot_to_source(names: list[str], source: list[str]) -> np.ndarray:
    """Ma trận 0/1 (cột sau tiền xử lý × cột gốc). Cột one-hot "<cột>_<giá trị>" của các cột categorical
    trong features.yaml thuộc về <cột>; các cột khác giữ nguyên tên qua tiền xử lý."""
    categorical = [c for c in config.load_yaml("features")["categorical"] if c in source]
    index = {c: i for i, c in enumerate(source)}
    matrix = np.zeros((len(names), len(source)))
    for row, name in enumerate(names):
        owners = [name] if name in index else [c for c in categorical if name.startswith(f"{c}_")]
        if len(owners) != 1:
            raise ValueError(f"Không biết cột {name!r} sau tiền xử lý thuộc cột gốc nào")
        matrix[row, index[owners[0]]] = 1.0
    return matrix


ALL_GROUPS = "all"          # shortcut_ablation: tên cách bỏ mọi nhóm cùng lúc
NO_GROUP = "none"           # shortcut_ablation: tên cách giữ đủ cột (mốc để so)


def ablation_sets(groups=None) -> dict[str, tuple[str, ...]]:
    """Các cách bỏ cột của shortcut_ablation: {tên: các nhóm bị bỏ}.  (A10)

    NO_GROUP (đủ cột), từng nhóm một, rồi ALL_GROUPS (bỏ mọi nhóm trong groups cùng lúc). groups: tên nhóm
    trong features.yaml → shortcut_candidates, mặc định là mọi nhóm, theo thứ tự trong file.
    """
    known = list(config.load_yaml("features")["shortcut_candidates"])
    groups = known if groups is None else list(groups)
    unknown = [g for g in groups if g not in known]
    if unknown or not groups:
        raise ValueError(f"groups phải là các nhóm trong features.yaml {known}, nhận {groups}")
    if {NO_GROUP, ALL_GROUPS} & set(groups):
        raise ValueError(f"Tên nhóm {NO_GROUP!r}, {ALL_GROUPS!r} dành cho shortcut_ablation")
    sets = {NO_GROUP: (), **{g: (g,) for g in groups}}
    if len(groups) > 1:
        sets[ALL_GROUPS] = tuple(groups)
    return sets


def shortcut_ablation(train: pd.DataFrame, tests: dict[str, pd.DataFrame], target: str = config.LABEL_FAMILY,
                      groups=None, model_name: str = "xgb", seed: int = config.RANDOM_STATE, shap_rows: int = 0,
                      repeats: int = 0, frac: float = 0.9, callback=None) -> pd.DataFrame:
    """Train lại model_name sau khi bỏ từng nhóm cột nghi là lối tắt, đánh giá trên từng tập test.  (A10)

    - Các cách bỏ: ablation_sets(groups), gồm NO_GROUP (đủ cột, mốc để so), từng nhóm một và ALL_GROUPS. Cột
      đưa vào mô hình: preprocessing.feature_columns(train, exclude_groups=...). Mô hình: make_classifier với
      cấu hình mặc định, fit trên toàn bộ train[target].
    - tests: {tên: DataFrame}, ví dụ {"S4": test}; mỗi mô hình được đánh giá trên mọi tập test bằng
      evaluate.evaluate (nhãn test[target], dự đoán và attack_score của predict_with_score).
    - shap_rows > 0: thêm "shap_share", tỉ lệ độ quan trọng của từng cột (trung bình |attack_shap|, chia tổng)
      trên mẫu phân tầng theo họ shap_rows dòng của tập test: cho biết mô hình chuyển sang cột nào khi mất
      một nhóm. Chỉ dùng với mô hình cây (shap_values).
    - repeats > 0: mỗi cách bỏ train thêm repeats lần, lần r (1..repeats) trên tập con ngẫu nhiên tỉ lệ frac
      của train lấy bằng seed + r, nên mọi cách bỏ dùng chung các tập con và so được theo từng cặp. Cho biết
      kết quả dao động bao nhiêu khi dữ liệu train đổi một chút. SHAP chỉ tính ở lần train trên toàn bộ train.
    - callback(row): gọi sau mỗi (cách bỏ, lần train, tập test), ví dụ để ghi nhật ký ngay.
    Trả về DataFrame, mỗi dòng một (cách bỏ, lần train, tập test): dropped, repeat (0: toàn bộ train), test,
    excluded (các cột bị bỏ có trong train), n_features, n_train, fit_seconds, predict_seconds, các khoá của
    evaluate.evaluate (và shap_share ở repeat 0).

    Đọc kết quả: bỏ một nhóm mà kết quả trong cùng mạng (S1, S2) giảm ít, còn kết quả trên mạng khác (S4)
    tăng, nghĩa là mô hình trước đó dựa vào lối tắt. Kết quả gần như không đổi chưa chắc nhóm đó vô hại: mô
    hình có thể chuyển sang cột tương quan (xem shap_share).
    """
    if repeats and not 0 < frac < 1:
        raise ValueError(f"frac phải trong (0, 1), nhận {frac}")
    full = preprocessing.feature_columns(train)
    rows = []
    for name, excluded_groups in ablation_sets(groups).items():
        cols = preprocessing.feature_columns(train, exclude_groups=excluded_groups)
        for repeat in range(repeats + 1):
            part = train if repeat == 0 else train.sample(frac=frac, random_state=seed + repeat)
            model = classifiers.make_classifier(model_name, seed=seed)
            start = time.perf_counter()
            model.fit(part[cols], part[target])
            fit_seconds = time.perf_counter() - start
            for test_name, test in tests.items():
                start = time.perf_counter()
                y_pred, score = classifiers.predict_with_score(model, test[cols])
                row = {"dropped": name, "repeat": repeat, "test": test_name,
                       "excluded": [c for c in full if c not in cols], "n_features": len(cols),
                       "n_train": len(part), "fit_seconds": round(fit_seconds, 1),
                       "predict_seconds": round(time.perf_counter() - start, 1),
                       **evaluate.evaluate(test[target], y_pred, score)}
                if shap_rows and repeat == 0:
                    sample = data.sample_stratified(test, shap_rows, by=config.LABEL_FAMILY,
                                                    min_per_class=max(1, shap_rows // 20), seed=seed)
                    share = importance(attack_shap(shap_values(model, sample[cols])))
                    row["shap_share"] = {c: round(float(v), 4) for c, v in (share / share.sum()).items()}
                rows.append(row)
                if callback is not None:
                    callback(row)
    return pd.DataFrame(rows)


def worst_misses(y_true, y_pred, score, benign_label="benign", k: int = 20) -> np.ndarray:
    """Vị trí của k flow tấn công bị bỏ sót mà mô hình tự tin nhất (score thấp nhất).  (A11)"""
    raise NotImplementedError("A11: worst_misses")
