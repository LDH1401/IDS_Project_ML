"""Kiểm tra bộ phân loại (A6, A7): 7 mô hình, điểm "là tấn công", dự đoán theo khúc, bước lấy mẫu."""
import pickle

import numpy as np
import pandas as pd
import pytest
from helpers import make_flows
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from src import config, preprocessing
from src.models import classifiers

MODELS = classifiers.MODEL_NAMES
PROBA_MODELS = [m for m in MODELS if m != "svm"]       # svm chỉ có decision_function
SAMPLING = ("undersample", "smote")                    # hai cách có bước lấy mẫu trong Pipeline (A7)


def _flows(seed=0):
    """Dữ liệu giả có tín hiệu: flow tấn công nhiều gói hơn và TTL khác Benign. 600 dòng train, 300 dòng test."""
    df = make_flows(900, seed=seed, n_duplicates=0)
    attack = df[config.LABEL_BIN] == 1
    df.loc[attack, "IN_PKTS"] += 200
    df.loc[attack, "MIN_TTL"] = 254
    df.loc[~attack, "MIN_TTL"] = 62
    return df.iloc[:600], df.iloc[600:]


@pytest.fixture(scope="module")
def flows():
    train, test = _flows()
    return train, test, preprocessing.feature_columns(train)


@pytest.fixture(scope="module")
def fitted(flows):
    """Mỗi mô hình fit một lần trên label_family, dùng chung cho các test bên dưới."""
    train, _, cols = flows
    return {name: classifiers.make_classifier(name).fit(train[cols], train[config.LABEL_FAMILY]) for name in MODELS}


@pytest.fixture(scope="module")
def fitted_sampling(flows):
    """Mỗi (mô hình, cách lấy mẫu) fit một lần trên label_family."""
    train, _, cols = flows
    return {(name, imbalance): classifiers.make_classifier(name, imbalance=imbalance)
            .fit(train[cols], train[config.LABEL_FAMILY]) for name in MODELS for imbalance in SAMPLING}


@pytest.mark.parametrize("name", MODELS)
def test_moi_mo_hinh_du_doan_nhan_ho_tan_cong(fitted, flows, name):
    train, test, cols = flows
    model = fitted[name]
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    assert set(y_pred) <= set(train[config.LABEL_FAMILY])
    assert score.shape == (len(test),) and np.isfinite(score).all()
    assert roc_auc_score(test[config.LABEL_BIN], score) > 0.9          # điểm cao = tấn công, không bị ngược dấu
    if name in PROBA_MODELS:
        assert score.min() >= 0 and score.max() <= 1                   # 1 - P(benign)


@pytest.mark.parametrize("name", MODELS)
def test_nhan_nhi_phan_cua_S4(flows, name):
    train, test, cols = flows
    model = classifiers.make_classifier(name).fit(train[cols], train[config.LABEL_BIN])
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    assert set(y_pred) <= {0, 1}
    assert roc_auc_score(test[config.LABEL_BIN], score) > 0.9


def test_decision_function_dung_dau_khi_benign_khong_dung_dau(flows):
    # Nhãn chuỗi "attack" < "benign": lớp Benign là classes_[1], decision_function dương nghĩa là Benign
    train, test, cols = flows
    y = np.where(train[config.LABEL_BIN] == 1, "attack", config.BENIGN)
    model = classifiers.make_classifier("svm").fit(train[cols], y)
    assert list(model.classes_) == ["attack", config.BENIGN]
    assert roc_auc_score(test[config.LABEL_BIN], classifiers.attack_score(model, test[cols])) > 0.9


def test_attack_score_bao_loi_khi_khong_co_benign(flows):
    train, test, cols = flows
    attacks = train[train[config.LABEL_BIN] == 1]
    model = classifiers.make_classifier("dt").fit(attacks[cols], attacks[config.LABEL_FAMILY])
    with pytest.raises(ValueError, match="Benign"):
        classifiers.attack_score(model, test[cols])


@pytest.mark.parametrize("name", MODELS)
def test_tien_xu_ly_theo_loai_mo_hinh(fitted, flows, name):
    train, test, cols = flows
    model = fitted[name]
    kind = "tree" if name in classifiers.TREE_MODELS else "distance"
    expected = preprocessing.build_preprocessor(kind=kind).fit(train[cols]).transform(test[cols])
    assert [step for step, _ in model.steps] == ["columns", "model"]
    pd.testing.assert_frame_equal(classifiers.preprocessor(model).transform(test[cols]), expected)  # SHAP (A9)


def test_class_weight_va_none():
    weight = {"lr": lambda m: m.class_weight, "dt": lambda m: m.class_weight, "rf": lambda m: m.class_weight,
              "svm": lambda m: m.named_steps["svc"].class_weight,
              "nb": lambda m: m.class_weight, "xgb": lambda m: m.class_weight}
    for name, get in weight.items():
        assert get(classifiers.make_classifier(name, imbalance="class_weight")[-1]) == "balanced"
        assert get(classifiers.make_classifier(name)[-1]) is None      # mặc định: không xử lý (A7 chọn)
        for imbalance in ("none", *SAMPLING):                          # lấy mẫu thì không dùng trọng số lớp
            assert get(classifiers.make_classifier(name, imbalance=imbalance)[-1]) is None
    # KNN không có trọng số lớp: hai lựa chọn cho cùng một mô hình
    assert (classifiers.make_classifier("knn", imbalance="class_weight")[-1].get_params()
            == classifiers.make_classifier("knn", imbalance="none")[-1].get_params())


def test_naive_bayes_can_bang_nghia_la_tien_nghiem_deu(flows):
    train, _, cols = flows
    for imbalance, uniform in (("class_weight", True), ("none", False)):
        model = classifiers.make_classifier("nb", imbalance=imbalance).fit(train[cols], train[config.LABEL_FAMILY])
        prior = model[-1].estimator_.class_prior_
        assert np.allclose(prior, 1 / len(prior)) == uniform


def test_xgboost_tra_lai_nhan_goc(fitted, flows):
    _, test, cols = flows
    model = fitted["xgb"]
    assert list(model.classes_) == sorted(model.classes_)
    proba = model.predict_proba(test[cols])
    assert proba.shape == (len(test), len(model.classes_))
    np.testing.assert_array_equal(model.predict(test[cols]), model.classes_[proba.argmax(axis=1)])


def test_tham_so_sai():
    with pytest.raises(ValueError, match="name"):
        classifiers.make_classifier("svc")
    with pytest.raises(ValueError, match="imbalance"):
        classifiers.make_classifier("lr", imbalance="balanced")
    with pytest.raises(ValueError, match="chunk_rows"):
        classifiers.predict_with_score(None, None, chunk_rows=0)


@pytest.mark.parametrize("name", MODELS)
def test_du_doan_theo_khuc_giong_mot_luot(fitted, flows, name):
    _, test, cols = flows
    model = fitted[name]
    y_pred, score = classifiers.predict_with_score(model, test[cols], chunk_rows=7)
    np.testing.assert_array_equal(y_pred, model.predict(test[cols]))
    np.testing.assert_allclose(score, classifiers.attack_score(model, test[cols]))


@pytest.mark.parametrize("name", MODELS)
def test_clone_va_pickle(fitted, flows, name):
    _, test, cols = flows
    model = fitted[name]
    assert not hasattr(clone(model)[-1], "classes_")                  # clone: bản chưa fit, cùng tham số
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(test[cols]), model.predict(test[cols]))
    np.testing.assert_allclose(classifiers.attack_score(restored, test[cols]),
                               classifiers.attack_score(model, test[cols]))


def test_undersample_strategy():
    y = np.array(["benign"] * 100 + ["dos"] * 20 + ["recon"] * 10, dtype=object)
    assert classifiers.undersample_strategy(y) == {"benign": 30}       # Benign còn bằng tổng số dòng tấn công
    assert classifiers.undersample_strategy(np.array([0] * 100 + [1] * 10, dtype="int8")) == {0: 10}   # S4
    assert classifiers.undersample_strategy(np.array(["benign"] * 10 + ["dos"] * 20)) == {}   # Benign đã ít hơn
    assert classifiers.undersample_strategy(np.array(["benign"] * 10)) == {}
    assert classifiers.undersample_strategy(np.array(["dos"] * 10 + ["recon"] * 5)) == {}


def test_smote_strategy():
    y = np.array(["benign"] * 100 + ["dos"] * 70 + ["recon"] * 10 + ["other"] * 5, dtype=object)
    # T = 100 // 3 = 33: recon lên 33 dòng; dos đã đông hơn T, other không đủ láng giềng: giữ nguyên
    assert classifiers.smote_strategy(y) == {"recon": 33}
    assert classifiers.smote_strategy(np.array([0] * 100 + [1] * 10, dtype="int8")) == {1: 100}   # S4
    assert classifiers.smote_strategy(np.array(["dos"] * 10 + ["recon"] * 50)) == {}
    assert classifiers.smote_strategy(np.array(["benign"] * 10)) == {}


@pytest.mark.parametrize("imbalance", SAMPLING)
@pytest.mark.parametrize("name", MODELS)
def test_lay_mau_trong_pipeline(fitted_sampling, flows, name, imbalance):
    train, test, cols = flows
    model = fitted_sampling[name, imbalance]
    assert [step for step, _ in model.steps] == ["columns", classifiers.SAMPLER_STEP, "model"]
    y_pred, score = classifiers.predict_with_score(model, test[cols])   # predict bỏ qua bước lấy mẫu
    assert len(y_pred) == len(test) and set(y_pred) <= set(train[config.LABEL_FAMILY])
    assert roc_auc_score(test[config.LABEL_BIN], score) > 0.9


@pytest.mark.parametrize("imbalance", SAMPLING)
def test_so_dong_moi_lop_sau_lay_mau(fitted_sampling, flows, imbalance):
    # GaussianNB đếm số dòng mỗi lớp nó nhận: đúng bằng số dòng mà hàm chọn số mẫu yêu cầu
    train, _, _ = flows
    y = train[config.LABEL_FAMILY]
    strategy = {"undersample": classifiers.undersample_strategy, "smote": classifiers.smote_strategy}[imbalance]
    changed = strategy(y)
    assert changed                                                     # dữ liệu giả có lớp cần lấy mẫu
    model = fitted_sampling["nb", imbalance]
    seen = dict(zip(model.classes_, model[-1].estimator_.class_count_))
    assert seen == {**y.value_counts().to_dict(), **changed}


@pytest.mark.parametrize("imbalance", SAMPLING)
@pytest.mark.parametrize("name", ["dt", "xgb", "lr"])
def test_tien_xu_ly_khi_lay_mau(fitted_sampling, flows, name, imbalance):
    # SMOTE đo khoảng cách nên mọi mô hình, kể cả cây, dùng kind="distance"; undersample giữ kiểu của mô hình.
    # Tiền xử lý fit trên toàn bộ train, trước bước lấy mẫu.
    train, test, cols = flows
    kind = "distance" if imbalance == "smote" or name not in classifiers.TREE_MODELS else "tree"
    expected = preprocessing.build_preprocessor(kind=kind).fit(train[cols]).transform(test[cols])
    got = classifiers.preprocessor(fitted_sampling[name, imbalance]).transform(test[cols])
    pd.testing.assert_frame_equal(got, expected)


@pytest.mark.parametrize("imbalance", SAMPLING)
def test_lay_mau_lap_lai_duoc(fitted_sampling, flows, imbalance):
    train, test, cols = flows
    again = classifiers.make_classifier("dt", imbalance=imbalance).fit(train[cols], train[config.LABEL_FAMILY])
    np.testing.assert_array_equal(again.predict(test[cols]), fitted_sampling["dt", imbalance].predict(test[cols]))


@pytest.mark.parametrize("imbalance", SAMPLING)
@pytest.mark.parametrize("name", MODELS)
def test_clone_va_pickle_khi_lay_mau(fitted_sampling, flows, name, imbalance):
    _, test, cols = flows
    model = fitted_sampling[name, imbalance]
    assert not hasattr(clone(model)[-1], "classes_")
    restored = pickle.loads(pickle.dumps(model))                       # hàm chọn số mẫu là hàm cấp module
    np.testing.assert_allclose(classifiers.attack_score(restored, test[cols]),
                               classifiers.attack_score(model, test[cols]))
