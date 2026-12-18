"""Bộ phân loại có giám sát; chạy TRƯỚC trong hệ lai.  Phụ trách: A (A6–A8)

Thư viện nặng (xgboost, optuna, imblearn) import bên trong hàm để module nhẹ khi chưa cần.

Cách dùng (A6):
    model = make_classifier("xgb")                        # Pipeline chưa fit
    model.fit(train[cols], train["label_family"])
    y_pred, score = predict_with_score(model, test[cols])  # score: điểm "là tấn công"
Đặc trưng sau tiền xử lý (SHAP, A9): preprocessor(model).transform(X); mô hình đã fit: model[-1].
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
IMBALANCE_OPTIONS = ("none", "class_weight", "undersample", "smote")
DEFAULT_IMBALANCE = "none"            # A7 chọn (A02 mục 3); scripts/03_run_classifiers.py dùng cùng giá trị
TREE_MODELS = ("dt", "rf", "xgb")     # kind="tree" (trừ khi smote); các mô hình còn lại dùng kind="distance"
NYSTROEM_COMPONENTS = 500             # svm: số chiều của phép xấp xỉ kernel RBF
PREDICT_CHUNK_ROWS = 100_000          # predict_with_score: số dòng mỗi lượt
SAMPLER_STEP = "sample"               # tên bước lấy mẫu trong Pipeline (undersample, smote)
SMOTE_K_NEIGHBORS = 5                 # SMOTE: số láng giềng cùng lớp dùng để nội suy


def make_classifier(name: str, imbalance: str = DEFAULT_IMBALANCE, seed: int = config.RANDOM_STATE):
    """Trả về Pipeline CHƯA fit: tiền xử lý + (bước lấy mẫu) + mô hình.  (A6, A7)

    Các bước: các bước của preprocessing.build_preprocessor ("columns"; kind="tree" cho dt, rf, xgb,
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
        xgb  XGBClassifier (hist), 300 vòng, learning_rate=0.1, max_depth=8

    imbalance:
        "none"          không xử lý. Là mặc định (DEFAULT_IMBALANCE): A7 so sánh bốn cách ở S2 và chọn cách
                        này (A02 mục 3); A6 chạy S1, S2 lần đầu với "class_weight".
        "class_weight"  trọng số lớp "balanced" = n / (số lớp × số dòng của lớp). XGBoost, GaussianNB không
                        có tham số class_weight nên nhận sample_weight tương đương (LabelEncodedClassifier);
                        với GaussianNB điều này nghĩa là xác suất tiên nghiệm đều nhau giữa các lớp.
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
    if name not in MODEL_NAMES:
        raise ValueError(f"name phải là một trong {MODEL_NAMES}, nhận {name!r}")
    if imbalance not in IMBALANCE_OPTIONS:
        raise ValueError(f"imbalance phải là một trong {IMBALANCE_OPTIONS}, nhận {imbalance!r}")
    from imblearn.pipeline import Pipeline

    kind = "tree" if name in TREE_MODELS and imbalance != "smote" else "distance"
    steps = list(preprocessing.build_preprocessor(kind=kind, seed=seed).steps)
    if imbalance in ("undersample", "smote"):
        steps.append((SAMPLER_STEP, _sampler(imbalance, seed)))
    class_weight = "balanced" if imbalance == "class_weight" else None
    return Pipeline([*steps, ("model", _estimator(name, class_weight, seed))])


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
    is_benign = labels == _benign_label(labels)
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
    is_benign = labels == _benign_label(labels)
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


def tune(name: str, X, y, n_trials: int = 50, seed: int = config.RANDOM_STATE) -> dict:
    """Optuna + Stratified 5-fold, tối ưu macro-F1. Trả về tham số tốt nhất.  (A8)"""
    raise NotImplementedError("A8: tune")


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


def _benign_label(classes):
    """Nhãn của lớp Benign: 0 nếu nhãn là số (label_bin), "benign" nếu nhãn là chuỗi (label_family)."""
    return 0 if np.asarray(classes).dtype.kind in "biuf" else config.BENIGN


def _benign_index(classes) -> int:
    """Vị trí lớp Benign trong classes_."""
    classes = np.asarray(classes)
    benign = _benign_label(classes)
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
    from xgboost import XGBClassifier
    return LabelEncodedClassifier(
        XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=8, tree_method="hist", random_state=seed),
        class_weight=class_weight)
