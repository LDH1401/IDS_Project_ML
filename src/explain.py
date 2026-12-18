"""Giải thích mô hình và phân tích lỗi: SHAP, loại bỏ shortcut, case study.  Phụ trách: A (A9–A11)

shap được import bên trong hàm để module nhẹ khi chưa cần.

SHAP (A9), xem scripts/03_explain_shap.py:
    expl = shap_values(model, X)            # model: Pipeline đã fit từ classifiers.make_classifier
    attack = attack_shap(expl)              # một giá trị mỗi (dòng, cột), dương là đẩy về phía tấn công
    importance(attack)                      # trung bình |SHAP| của từng cột
    save_shap(expl, meta, "unsw", "S1", "xgb");  expl, meta = load_shap("unsw", "S1", "xgb")
Loại bỏ shortcut (A10), xem scripts/03_shortcut_ablation.py:
    table = shortcut_ablation(train, {"S4": test}, target="label_bin", shap_rows=2_000, repeats=5)
Case study (A11), xem scripts/03_case_study.py:
    cases = worst_misses(y_true, y_pred, score, k=10, balanced=True)     # vị trí các ca bỏ sót tự tin nhất
    identical_counts(train, test.iloc[cases], cols, by="label_family")  # bản sao trong train theo nhãn
    pair = contrast_shap(expl, meta["label_family"])     # SHAP của log(P(họ thật) / P(Benign)) từng ca
    plot_waterfall(pair, 0, ax)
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


def contrast_shap(expl, toward, against: str = config.BENIGN):
    """SHAP của log(P(toward) / P(against)) cho mô hình nhiều lớp: hiệu SHAP của hai lớp.  (A11)

    toward: tên một lớp, hoặc mỗi dòng một tên (ví dụ nhãn thật của từng ca bỏ sót). Với XGBoost nhiều lớp
    (softmax), hiệu đầu ra thô của hai lớp đúng bằng log(P(toward) / P(against)), nên base_values + tổng values
    cộng ra đúng tỉ số đó; dương là nghiêng về toward. Khác attack_shap (chỉ đầu ra của Benign): cho biết vì sao
    against thắng một lớp cụ thể, kể cả khi điểm của các lớp khác cũng thay đổi. Với cây của sklearn (đầu ra là
    xác suất) đó là hiệu hai xác suất.
    """
    values = np.asarray(expl.values)
    if values.ndim != 3:
        raise ValueError("contrast_shap cần Explanation nhiều đầu ra (mô hình nhiều lớp)")
    names = list(expl.output_names)
    toward = np.broadcast_to(np.asarray(toward, dtype=str), (len(values),))
    unknown = sorted(set(toward) - set(names)) + ([against] if against not in names else [])
    if unknown:
        raise ValueError(f"Không có lớp {unknown} trong output_names {names}")
    rows = np.arange(len(values))
    i, j = np.array([names.index(c) for c in toward], dtype=int), names.index(against)
    base = np.asarray(expl.base_values)
    return _shap().Explanation(values=values[rows, :, i] - values[:, :, j], base_values=base[rows, i] - base[:, j],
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


def worst_misses(y_true, y_pred, score, benign_label="benign", k: int = 20, balanced: bool = False) -> np.ndarray:
    """Vị trí (0..n-1) của k flow tấn công bị bỏ sót mà mô hình tự tin nhất là Benign.  (A11)

    Bỏ sót: nhãn thật khác benign_label nhưng dự đoán là benign_label. Tự tin nhất: score ("là tấn công", như
    classifiers.attack_score) thấp nhất; bằng điểm thì vị trí nhỏ trước. balanced=True: lấy lần lượt theo nhãn
    thật (ca tự tin nhất của mỗi họ, rồi ca thứ hai của mỗi họ...), để họ nào có ca bỏ sót cũng có mặt thay vì
    chỉ họ bị bỏ sót nhiều nhất. Trả về các vị trí theo thứ tự chọn, ít hơn k nếu không đủ ca bỏ sót.
    """
    y_true, y_pred, score = np.asarray(y_true), np.asarray(y_pred), np.asarray(score, dtype=float)
    if not len(y_true) == len(y_pred) == len(score):
        raise ValueError(f"y_true, y_pred, score phải cùng độ dài, nhận {len(y_true)}, {len(y_pred)}, {len(score)}")
    if k < 1:
        raise ValueError(f"k phải ≥ 1, nhận {k}")
    position = np.flatnonzero((y_true != benign_label) & (y_pred == benign_label))
    misses = pd.DataFrame({"position": position, "label": y_true[position], "score": score[position]})
    misses = misses.sort_values(["score", "position"], kind="stable")
    if balanced:
        misses["rank"] = misses.groupby("label", sort=False).cumcount()
        misses = misses.sort_values(["rank", "score", "position"], kind="stable")
    return misses["position"].to_numpy()[:k]


def identical_counts(reference: pd.DataFrame, rows: pd.DataFrame, columns: list[str], by: str) -> pd.DataFrame:
    """Với mỗi dòng của rows: số dòng của reference giống hệt nó ở mọi cột trong columns, tách theo giá trị
    của cột by, ví dụ nhãn họ.  (A11)

    Cho biết một ca bỏ sót có "bản sao" mang nhãn khác trong tập train không: cùng một vector đặc trưng mà vừa
    là Benign vừa là tấn công thì không mô hình nào dựa trên các cột này tách được. So bằng giá trị băm của
    từng dòng (pd.util.hash_pandas_object), nên giá trị phải bằng nhau tuyệt đối và cột phải cùng kiểu.
    Trả về DataFrame cùng index với rows, mỗi cột một giá trị của reference[by]; 0 nếu không có bản sao.
    """
    ref_key = pd.util.hash_pandas_object(reference[columns], index=False).to_numpy()
    row_key = pd.util.hash_pandas_object(rows[columns], index=False).to_numpy()
    counts = pd.crosstab(ref_key, reference[by].to_numpy())
    return counts.reindex(row_key, fill_value=0).set_axis(rows.index).rename_axis(None, axis=1)


def plot_waterfall(expl, row: int, ax, max_display: int = 8, xlabel: str = "SHAP theo hướng tấn công (log-odds)"):
    """Waterfall của dòng row trong Explanation hai chiều (attack_shap, contrast_shap) trên ax.  (A11)

    Từ dưới lên: các cột ngoài max_display - 1 cột có |SHAP| lớn nhất của dòng này gộp một thanh, rồi các cột
    đó, thanh lớn nhất trên cùng. Thanh bắt đầu ở giá trị nền E[f(x)] (đường chấm) và kết thúc ở f(x) (đường
    liền). Thanh đỏ là SHAP dương (về phía tấn công), xanh lục (màu benign của plots.COLORS) là âm (về phía
    Benign). Nhãn trục tung: "cột = giá trị". Tự vẽ thay cho shap.plots.waterfall vì hàm đó không nhận ax, nên
    không ghép nhiều ca vào một hình được.
    """
    from src import plots

    values = np.asarray(expl.values[row], dtype=float)
    data = np.asarray(expl.data[row], dtype=float)
    base = float(np.ravel(expl.base_values)[row] if np.ndim(expl.base_values) else expl.base_values)
    order = np.argsort(-np.abs(values), kind="stable")
    top, rest = order[:max_display - 1], order[max_display - 1:]
    items = [(f"{len(rest)} đặc trưng còn lại", values[rest].sum())] if len(rest) else []
    items += [(f"{expl.feature_names[i]} = {_fmt_value(data[i])}", values[i]) for i in top[::-1]]
    ends = base + np.cumsum([value for _, value in items])
    low, high = min(base, ends.min()), max(base, ends.max())
    pad = 0.3 * ((high - low) or 1.0)       # chỗ cho số ghi ở đầu thanh, không đè lên nhãn trục tung
    start = base
    for y, (_, value) in enumerate(items):
        ax.barh(y, value, left=start, height=0.6, color=plots.COLORS["attack" if value > 0 else "benign"])
        ax.annotate(f"{value:+.2f}", (start + value, y), xytext=(3 if value > 0 else -3, 0),
                    textcoords="offset points", ha="left" if value > 0 else "right", va="center", fontsize=8)
        start += value
    ax.axvline(base, color="#666666", lw=1, ls=":")
    ax.axvline(start, color="#191919", lw=1)
    ax.set_yticks(range(len(items)), [label for label, _ in items])
    ax.set_ylim(-0.6, len(items) + 0.4)
    ax.text(base, len(items) - 0.1, f" E[f(x)] = {base:.2f}", color="#666666", fontsize=8, va="bottom")
    ax.text(start, len(items) - 0.5, f" f(x) = {start:.2f}", color="#191919", fontsize=8, va="bottom")
    ax.set_xlim(low - pad, high + pad)
    ax.set_xlabel(xlabel)
    return ax


def _fmt_value(value: float) -> str:
    """Giá trị đặc trưng gọn cho nhãn: số nguyên viết đủ, số thực 6 chữ số có nghĩa (L7_PROTO 91.126)."""
    if np.isnan(value):
        return "NaN"
    return f"{int(value)}" if float(value).is_integer() else f"{value:.6g}"
