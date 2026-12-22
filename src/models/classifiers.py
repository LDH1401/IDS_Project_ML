"""Bộ phân loại có giám sát; chạy TRƯỚC trong hệ lai.  Phụ trách: A (A6–A8, A14)

Thư viện nặng (xgboost, optuna, imblearn, tabpfn) import bên trong hàm để module nhẹ khi chưa cần.

Cách dùng (A6):
    model = make_classifier("xgb")                        # Pipeline chưa fit
    model.fit(train[cols], train["label_family"])
    y_pred, score = predict_with_score(model, test[cols])  # score: điểm "là tấn công"
Đặc trưng sau tiền xử lý (SHAP, A9): preprocessor(model).transform(X); mô hình đã fit: model[-1].
Tuning (A8): study = tune("xgb", X, y); make_classifier("xgb", params=study.best_params).
TabPFN (A14): make_classifier("tabpfn"), train trên training_rows(train, "tabpfn") (tối đa 10 nghìn dòng); chạy trên
GPU nếu có. Tập train lớn hơn: mỗi lượt ensemble nhìn một tập con (scripts/03_run_tabpfn.py, context_subsets).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from src import config, preprocessing

MODEL_NAMES = ("lr", "nb", "knn", "dt", "svm", "rf", "xgb")
OPTIONAL_MODELS = ("tabpfn",)         # A14, cần thư viện tabpfn; make classify không chạy (xem make tabpfn)
IMBALANCE_OPTIONS = ("none", "class_weight", "undersample", "smote")
DEFAULT_IMBALANCE = "none"            # A7 chọn (A02 mục 3); scripts/03_run_classifiers.py dùng cùng giá trị
TREE_MODELS = ("dt", "rf", "xgb")     # kind="tree" (trừ khi smote); các mô hình còn lại dùng kind="distance"
NYSTROEM_COMPONENTS = 500             # svm: số chiều của phép xấp xỉ kernel RBF
PREDICT_CHUNK_ROWS = 100_000          # predict_with_score: số dòng mỗi lượt
SAMPLER_STEP = "sample"               # tên bước lấy mẫu trong Pipeline (undersample, smote)
SMOTE_K_NEIGHBORS = 5                 # SMOTE: số láng giềng cùng lớp dùng để nội suy
XGB_PARAMS = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 8}   # tham số của A6
# A14: 2 lượt ensemble thay cho mặc định 8 của thư viện để chạy kịp trên CPU; ở 1.000 dòng train, 8 lượt chậm hơn
# 3,5–5,6 lần mà macro-F1 chỉ chênh −0,001 (UNSW) và +0,005 (CIC-2018) (lượt C6). Có GPU thì
# scripts/03_run_tabpfn.py truyền n_estimators=8 qua params.
TABPFN_PARAMS = {"n_estimators": 2}
# SVM và KNN không chạy nổi trên hàng triệu dòng: giới hạn số dòng train (kế hoạch mục 8.3, training_rows).
# TabPFN v2 được huấn luyện trước cho tối đa 10 nghìn dòng train.
MAX_TRAIN_ROWS = {"svm": 50_000, "knn": 100_000, "tabpfn": 10_000}
SUBSAMPLE_MIN_PER_CLASS = 1_000       # training_rows: họ có không quá chừng này dòng giữ hết
TUNE_SPLITS = 5                       # tune: số fold của Stratified K-fold
TUNABLE_MODELS = ("xgb",)             # mô hình có không gian tìm kiếm trong tune (_suggest)
# params của make_classifier đặt vào bước "model" của Pipeline; xgb, nb được bọc trong LabelEncodedClassifier
_PARAM_PREFIX = {"nb": "estimator__", "xgb": "estimator__"}


def make_classifier(name: str, imbalance: str = DEFAULT_IMBALANCE, seed: int = config.RANDOM_STATE,
                    params: dict | None = None):
    """Trả về Pipeline CHƯA fit: tiền xử lý + (bước lấy mẫu) + mô hình.  (A6, A7, A8)

    Các bước: các bước của preprocessing.build_preprocessor ("columns"; kind="tree" cho dt, rf, xgb, tabpfn,
    kind="distance" cho lr, nb, knn, svm và cho mọi mô hình khi imbalance="smote"), bước SAMPLER_STEP nếu
    imbalance là "undersample" hoặc "smote", rồi "model". Pipeline của imblearn: bước lấy mẫu chỉ chạy lúc
    fit, predict và transform bỏ qua nó. imblearn không nhận Pipeline lồng ở giữa nên các bước tiền xử lý
    được trải ra; phần tiền xử lý là preprocessor(model).

    Mô hình (tham số mặc định, A8 sẽ tuning mô hình tốt nhất):
        lr   LogisticRegression (lbfgs, softmax nhiều lớp), max_iter=1000
        nb   GaussianNB
        knn  KNeighborsClassifier, k=5
        dt   DecisionTreeClassifier, không giới hạn độ sâu
        svm  Nystroem (xấp xỉ kernel RBF, NYSTROEM_COMPONENTS chiều) + LinearSVC; chỉ train trên tập con
             (xem scripts/03_run_classifiers.py)
        rf   RandomForestClassifier, 100 cây
        xgb  XGBClassifier (hist), XGB_PARAMS: 300 vòng, learning_rate=0.1, max_depth=8
        tabpfn  TabPFN v2 (A14; OPTIONAL_MODELS, không có trong MODEL_NAMES), TABPFN_PARAMS; xem _estimator.
             Tiền xử lý kind="tree" với one_hot=False: TabPFN tự xử lý cột hạng mục, và chạy chậm dần theo
             số cột. Chỉ train trên tập con (training_rows, MAX_TRAIN_ROWS)
    params: ghi đè tham số của mô hình, đặt tên như ở mô hình gốc, ví dụ {"max_depth": 6} cho xgb (tham số
        tìm được bằng tune, A8). svm gồm hai bước nên ghi cả tên bước: {"svc__C": 0.5}.

    imbalance:
        "none"          không xử lý. Là mặc định (DEFAULT_IMBALANCE): A7 so sánh bốn cách ở S2 và chọn cách
                        này (A02 mục 3); A6 chạy S1, S2 lần đầu với "class_weight".
        "class_weight"  trọng số lớp "balanced" = n / (số lớp × số dòng của lớp). XGBoost, GaussianNB không
                        có tham số class_weight nên nhận sample_weight tương đương (LabelEncodedClassifier);
                        với GaussianNB điều này nghĩa là xác suất tiên nghiệm đều nhau giữa các lớp.
                        TabPFN nhận balance_probabilities=True (chia xác suất cho tỉ lệ của lớp trong train).
                        KNN không có cơ chế trọng số lớp: "class_weight" với knn giống hệt "none".
        "undersample"   bỏ bớt dòng Benign ngẫu nhiên cho bằng tổng số dòng tấn công (Benign : tấn công = 1 : 1);
                        các họ tấn công giữ nguyên. Xem undersample_strategy.
        "smote"         sinh thêm dòng cho các họ tấn công bằng SMOTE (nội suy giữa một dòng và một trong
                        SMOTE_K_NEIGHBORS láng giềng gần nhất cùng họ), mỗi họ lên ít nhất
                        số dòng Benign / số họ tấn công; Benign giữ nguyên. Xem smote_strategy.
                        SMOTE đo khoảng cách nên chạy sau tiền xử lý kind="distance" (log1p rồi chuẩn hoá), kể
                        cả với cây: log1p và chuẩn hoá là phép biến đổi đơn điệu từng cột nên cây chia dữ liệu
                        train gần như cũ, chỉ khác vị trí ngưỡng và sai số float32 (A02 mục 3 đo ảnh hưởng
                        này). Cột one-hot và cột mã (TCP_FLAGS, ...) cũng bị nội suy, nên dòng sinh ra có thể
                        mang giá trị lẻ ở các cột này.
        Với "undersample" và "smote" mô hình không dùng trọng số lớp (class_weight=None). Hai bước lấy mẫu
        chỉ áp dụng cho dữ liệu đưa vào fit: script giới hạn số dòng train của svm, knn TRƯỚC khi fit, nên
        việc lấy mẫu áp dụng trên tập con đó.
    """
    if name not in (*MODEL_NAMES, *OPTIONAL_MODELS):
        raise ValueError(f"name phải là một trong {(*MODEL_NAMES, *OPTIONAL_MODELS)}, nhận {name!r}")
    if imbalance not in IMBALANCE_OPTIONS:
        raise ValueError(f"imbalance phải là một trong {IMBALANCE_OPTIONS}, nhận {imbalance!r}")
    from imblearn.pipeline import Pipeline

    kind = "tree" if name in (*TREE_MODELS, "tabpfn") and imbalance != "smote" else "distance"
    one_hot = not (name == "tabpfn" and kind == "tree")
    steps = list(preprocessing.build_preprocessor(kind=kind, seed=seed, one_hot=one_hot).steps)
    if imbalance in ("undersample", "smote"):
        steps.append((SAMPLER_STEP, _sampler(imbalance, seed)))
    class_weight = "balanced" if imbalance == "class_weight" else None
    model = Pipeline([*steps, ("model", _estimator(name, class_weight, seed))])
    if params:
        prefix = f"model__{_PARAM_PREFIX.get(name, '')}"
        model.set_params(**{prefix + key: value for key, value in params.items()})
    return model


def training_rows(train, model_name: str):
    """Tập train của mô hình: toàn bộ, hoặc mẫu phân tầng nếu mô hình bị giới hạn số dòng (MAX_TRAIN_ROWS).

    Lấy mẫu phân tầng theo họ tấn công (data.sample_stratified): họ có không quá SUBSAMPLE_MIN_PER_CLASS dòng
    giữ hết, họ lớn hơn được ít nhất chừng ấy dòng, phần còn lại chia theo tỉ lệ số dòng. Dùng chung cho
    make classify (A6) và make attack (A12), để hai nơi train đúng một mô hình.
    """
    from src import data

    limit = MAX_TRAIN_ROWS.get(model_name)
    if limit is None or len(train) <= limit:
        return train
    return data.sample_stratified(train, limit, by=config.LABEL_FAMILY, min_per_class=SUBSAMPLE_MIN_PER_CLASS)


def target_col(scenario: str) -> str:
    """Cột nhãn của một kịch bản: S4 so sánh hai mạng khác nhau nên dùng nhãn nhị phân (label_bin), các kịch
    bản khác dùng họ tấn công (label_family)."""
    return config.LABEL_BIN if scenario == "S4" else config.LABEL_FAMILY


def preprocessor(model):
    """Phần tiền xử lý của Pipeline từ make_classifier (bỏ bước lấy mẫu và mô hình).

    preprocessor(model).transform(X) là đặc trưng mô hình nhận lúc predict (SHAP, A9). Không dùng
    model[:-1]: khi có bước lấy mẫu, model[:-1] kết thúc bằng bước đó và không có transform.
    """
    return model[:-2] if SAMPLER_STEP in model.named_steps else model[:-1]


def undersample_strategy(y) -> dict:
    """Số dòng giữ lại khi imbalance="undersample": {nhãn Benign: tổng số dòng tấn công}.  (A7)

    Các họ tấn công giữ nguyên. Không bỏ dòng nào nếu Benign đã ít hơn tổng số dòng tấn công, hoặc y thiếu
    Benign hay thiếu tấn công. Nhãn Benign: 0 nếu nhãn là số (label_bin), "benign" nếu nhãn là chuỗi.
    """
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    is_benign = labels == benign_label(labels)
    n_benign, n_attack = int(counts[is_benign].sum()), int(counts[~is_benign].sum())
    if not is_benign.any() or n_attack == 0 or n_benign <= n_attack:
        return {}
    return {labels[is_benign][0]: n_attack}


def smote_strategy(y) -> dict:
    """Số dòng sau SMOTE của các lớp được sinh thêm khi imbalance="smote".  (A7)

    Mỗi lớp tấn công có ít hơn T = số dòng Benign // số lớp tấn công được nâng lên T dòng, nên tổng số dòng
    tấn công xấp xỉ số dòng Benign (lớp đã đông hơn T giữ nguyên). Benign giữ nguyên. Với nhãn nhị phân
    (label_bin, S4) lớp tấn công được nâng lên bằng Benign. Lớp có không quá SMOTE_K_NEIGHBORS dòng giữ
    nguyên vì SMOTE cần đủ láng giềng trong cùng lớp; y thiếu Benign thì không sinh thêm dòng nào.
    """
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    is_benign = labels == benign_label(labels)
    n_attack_classes = int((~is_benign).sum())
    if not is_benign.any() or n_attack_classes == 0:
        return {}
    target = int(counts[is_benign].sum()) // n_attack_classes
    return {label: target for label, n, benign in zip(labels, counts, is_benign)
            if not benign and SMOTE_K_NEIGHBORS < n < target}


def attack_score(model, X) -> np.ndarray:
    """Điểm "là tấn công" của mỗi flow (càng cao càng nghi ngờ), dùng cho PR-AUC và FPR tại DR 95%.  (A6)

    - Mô hình có predict_proba: 1 - P(Benign), tức tổng xác suất của mọi họ tấn công.
    - Mô hình chỉ có decision_function (svm): giá trị quyết định của lớp Benign, đổi dấu (nhị phân: giá trị
      quyết định theo hướng lớp tấn công). Không nằm trong [0, 1] nhưng chỉ thứ tự của điểm là quan trọng.
    Lớp Benign là 0 nếu nhãn là số (label_bin, S4), "benign" nếu nhãn là chuỗi (label_family), giống
    evaluate.evaluate.
    """
    i = _benign_index(model.classes_)
    if hasattr(model, "predict_proba"):
        return 1.0 - model.predict_proba(X)[:, i]
    return _decision_score(np.asarray(model.decision_function(X), dtype=float), i)


def predict_with_score(model, X, chunk_rows: int = PREDICT_CHUNK_ROWS) -> tuple[np.ndarray, np.ndarray]:
    """(nhãn dự đoán, attack_score) của X, tính theo từng khúc chunk_rows dòng.

    - Mỗi khúc chỉ chạy mô hình một lần: nhãn là lớp có xác suất (svm: giá trị quyết định) cao nhất, đúng
      cách predict của 7 mô hình ở đây chọn nhãn, nên kết quả trùng với model.predict. Gọi predict rồi
      predict_proba riêng thì KNN phải tìm láng giềng hai lần.
    - Không biến đổi cả tập test một lượt: bước Nystroem của svm biến mỗi dòng thành NYSTROEM_COMPONENTS số,
      với 700 nghìn dòng test của S1 là gần 3 GB.
    """
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows phải ≥ 1, nhận {chunk_rows}")
    classes = np.asarray(model.classes_)
    i = _benign_index(classes)
    preds, scores = [], []
    for start in range(0, len(X), chunk_rows):
        part = X.iloc[start:start + chunk_rows]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(part)
            preds.append(classes[proba.argmax(axis=1)])
            scores.append(1.0 - proba[:, i])
        else:
            decision = np.asarray(model.decision_function(part), dtype=float)
            best = (decision > 0).astype(int) if decision.ndim == 1 else decision.argmax(axis=1)
            preds.append(classes[best])
            scores.append(_decision_score(decision, i))
    if not preds:
        return classes[:0], np.asarray([], dtype=float)
    return np.concatenate(preds), np.concatenate(scores)


def tune(name: str, X, y, n_trials: int = 50, seed: int = config.RANDOM_STATE, n_splits: int = TUNE_SPLITS,
         imbalance: str = DEFAULT_IMBALANCE, callbacks=None):
    """Tìm tham số bằng Optuna, chấm bằng macro-F1 trung bình của Stratified K-fold trên (X, y).  (A8)

    Trả về optuna.Study: study.best_params là tham số tốt nhất (đưa vào make_classifier(name, params=...)),
    study.best_value là macro-F1 kiểm định chéo của nó, study.trials_dataframe() là bảng các lượt thử.

    - Chỉ dùng dữ liệu truyền vào (tập train): tập test không tham gia chọn tham số.
    - Mọi lượt thử dùng chung các fold (chia một lần theo seed), nên điểm của các lượt so được với nhau.
      macro-F1 tính như evaluate.evaluate: trung bình F1 của các họ có trong fold kiểm định.
    - Lượt thử đầu tiên là tham số mặc định của make_classifier (A6), làm mốc để so: study.trials[0].
    - Bộ lấy mẫu TPE có seed nên chạy lại cho cùng kết quả. MedianPruner dừng sớm lượt thử có macro-F1
      trung bình các fold đã chạy thấp hơn trung vị của các lượt trước ở cùng fold (từ fold thứ hai, sau 5
      lượt đầu).
    - Không gian tìm kiếm: _suggest. Hiện chỉ có xgb (TUNABLE_MODELS), mô hình tốt nhất ở S2 (A02 mục 1).
    callbacks: truyền cho study.optimize, ví dụ để in tiến độ.
    """
    if name not in TUNABLE_MODELS:
        raise ValueError(f"tune chỉ hỗ trợ {TUNABLE_MODELS}, nhận {name!r}")
    if n_trials < 1:
        raise ValueError(f"n_trials phải ≥ 1, nhận {n_trials}")
    import optuna
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y)
    folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y))

    def objective(trial):
        params = _suggest(trial, name)
        scores = []
        for step, (fit_idx, val_idx) in enumerate(folds):
            model = make_classifier(name, imbalance=imbalance, seed=seed, params=params)
            model.fit(X.iloc[fit_idx], y[fit_idx])
            y_val = y[val_idx]
            scores.append(float(f1_score(y_val, model.predict(X.iloc[val_idx]), labels=np.unique(y_val),
                                         average="macro", zero_division=0)))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_macro_f1", scores)
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.enqueue_trial(_DEFAULT_TRIAL[name])
    study.optimize(objective, n_trials=n_trials, callbacks=callbacks)
    return study


class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Bọc mô hình cần nhãn số 0..K-1 (XGBoost) hoặc không có tham số class_weight (XGBoost, GaussianNB).

    - Nhãn được mã hoá thành 0..K-1 trước khi fit; predict trả lại nhãn gốc (chuỗi hoặc số), classes_ là
      nhãn gốc theo thứ tự tăng dần, khớp với các cột của predict_proba.
    - class_weight="balanced": fit với sample_weight = n / (số lớp × số dòng của lớp), giống
      class_weight="balanced" của sklearn. Trọng số tính trên dữ liệu đến tay mô hình, tức là SAU bước
      lấy mẫu nếu Pipeline có bước đó.
    """

    def __init__(self, estimator=None, class_weight=None):
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("LabelEncodedClassifier cần estimator")
        if self.class_weight not in (None, "balanced"):
            raise ValueError(f'class_weight phải là None hoặc "balanced", nhận {self.class_weight!r}')
        encoder = LabelEncoder().fit(y)
        self.classes_ = encoder.classes_
        y_code = encoder.transform(y)
        weight = None if self.class_weight is None else compute_sample_weight("balanced", y_code)
        self.estimator_ = clone(self.estimator).fit(X, y_code, sample_weight=weight)
        return self

    def predict(self, X):
        check_is_fitted(self)
        return self.classes_[np.asarray(self.estimator_.predict(X)).astype(int)]

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        check_is_fitted(self)
        return self.estimator_.predict_proba(X)


# Lượt thử đầu tiên của tune: đúng tham số của make_classifier. Tham số không có trong XGB_PARAMS lấy giá trị
# mặc định của XGBoost (min_child_weight, subsample, colsample_bytree, reg_lambda đều là 1).
_DEFAULT_TRIAL = {"xgb": {**XGB_PARAMS, "min_child_weight": 1.0, "subsample": 1.0, "colsample_bytree": 1.0,
                          "reg_lambda": 1.0}}


def _suggest(trial, name: str) -> dict:
    """Không gian tìm kiếm của tune. Khoảng của mỗi tham số chứa giá trị mặc định (_DEFAULT_TRIAL)."""
    if name == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"chưa có không gian tìm kiếm cho {name!r}")


def benign_label(classes):
    """Nhãn của lớp Benign: 0 nếu nhãn là số (label_bin), "benign" nếu nhãn là chuỗi (label_family)."""
    return 0 if np.asarray(classes).dtype.kind in "biuf" else config.BENIGN


def _benign_index(classes) -> int:
    """Vị trí lớp Benign trong classes_."""
    classes = np.asarray(classes)
    benign = benign_label(classes)
    found = np.flatnonzero(classes == benign)
    if not found.size:
        raise ValueError(f"Mô hình không có lớp Benign {benign!r} (các lớp: {list(classes)})")
    return int(found[0])


def _decision_score(decision: np.ndarray, benign_index: int) -> np.ndarray:
    """Điểm "là tấn công" từ decision_function. Nhị phân: giá trị dương nghĩa là classes_[1]."""
    if decision.ndim == 1:
        return decision if benign_index == 0 else -decision
    return -decision[:, benign_index]


def _sampler(imbalance: str, seed: int):
    """Bước lấy mẫu của imblearn cho imbalance="undersample" hoặc "smote"."""
    if imbalance == "undersample":
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(sampling_strategy=undersample_strategy, random_state=seed)
    from imblearn.over_sampling import SMOTE
    return SMOTE(sampling_strategy=smote_strategy, k_neighbors=SMOTE_K_NEIGHBORS, random_state=seed)


def _estimator(name: str, class_weight: str | None, seed: int):
    """Mô hình ở bước cuối của Pipeline, tham số mặc định của A6."""
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(class_weight=class_weight, max_iter=1000)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB
        return LabelEncodedClassifier(GaussianNB(), class_weight=class_weight)
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(class_weight=class_weight, random_state=seed)
    if name == "svm":
        from sklearn.kernel_approximation import Nystroem
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC
        return Pipeline([
            ("rbf", Nystroem(kernel="rbf", n_components=NYSTROEM_COMPONENTS, random_state=seed)),
            ("svc", LinearSVC(class_weight=class_weight, max_iter=5000, random_state=seed)),
        ])
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, class_weight=class_weight, n_jobs=-1, random_state=seed)
    if name == "tabpfn":
        return _tabpfn(class_weight, seed)
    from xgboost import XGBClassifier
    return LabelEncodedClassifier(
        XGBClassifier(**XGB_PARAMS, tree_method="hist", random_state=seed),
        class_weight=class_weight)


def _tabpfn(class_weight: str | None, seed: int):
    """TabPFN v2 (A14): mô hình đã huấn luyện trước, "fit" chỉ lưu tập train làm ngữ cảnh, dự đoán bằng một
    lượt chạy transformer trên cả tập train lẫn các dòng cần dự đoán.

    - Bản v2 tải được không cần tài khoản; các bản mới hơn (v2.5 trở đi) bắt đăng nhập Prior Labs để chấp
      nhận giấy phép. Trọng số (29 MB) tải về thư mục cache ở lần fit đầu tiên.
    - device="auto": GPU nếu có, không thì CPU. TabPFN mặc định từ chối chạy trên CPU với hơn 1.000 dòng vì
      chậm; ignore_pretraining_limits=True bỏ kiểm tra đó (và cả giới hạn 10 nghìn dòng train: tự giữ bằng
      training_rows).
    - Thời gian dự đoán tăng theo số dòng train × (số dòng train + số dòng cần dự đoán) × số cột × số lượt
      ensemble (n_estimators); xem scripts/03_run_tabpfn.py.
    """
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, **TABPFN_PARAMS, balance_probabilities=class_weight == "balanced",
        ignore_pretraining_limits=True, random_state=seed)
