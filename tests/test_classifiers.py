"""Kiểm tra bộ phân loại (A6–A8): 7 mô hình, điểm "là tấn công", dự đoán theo khúc, bước lấy mẫu, tuning."""
import pickle

import numpy as np
import pandas as pd
import pytest
from helpers import make_flows
from sklearn.base import clone
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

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


def test_params_ghi_de_tham_so_mo_hinh():
    model = classifiers.make_classifier("xgb", params={"max_depth": 3, "learning_rate": 0.05})
    assert (model[-1].estimator.max_depth, model[-1].estimator.learning_rate) == (3, 0.05)
    assert classifiers.make_classifier("xgb")[-1].estimator.max_depth == classifiers.XGB_PARAMS["max_depth"]
    assert classifiers.make_classifier("rf", params={"n_estimators": 10})[-1].n_estimators == 10
    assert classifiers.make_classifier("nb", params={"var_smoothing": 1e-3})[-1].estimator.var_smoothing == 1e-3
    assert classifiers.make_classifier("svm", params={"svc__C": 0.5})[-1].named_steps["svc"].C == 0.5


def test_luot_thu_mac_dinh_giong_make_classifier(flows):
    # Tham số ghi rõ ở lượt thử đầu của tune phải cho đúng mô hình mặc định của A6
    train, test, cols = flows
    y = train[config.LABEL_FAMILY]
    default = classifiers.make_classifier("xgb").fit(train[cols], y)
    explicit = classifiers.make_classifier("xgb", params=classifiers._DEFAULT_TRIAL["xgb"]).fit(train[cols], y)
    np.testing.assert_array_equal(explicit.predict_proba(test[cols]), default.predict_proba(test[cols]))


@pytest.fixture(scope="module")
def study(flows):
    train, _, cols = flows
    return classifiers.tune("xgb", train[cols], train[config.LABEL_FAMILY], n_trials=4, n_splits=3)


def test_tune_luot_dau_la_mac_dinh_va_cham_bang_macro_f1(study, flows):
    train, _, cols = flows
    X, y = train[cols], train[config.LABEL_FAMILY].to_numpy()
    assert len(study.trials) == 4
    assert study.trials[0].params == classifiers._DEFAULT_TRIAL["xgb"]
    assert set(study.best_params) == set(classifiers._DEFAULT_TRIAL["xgb"])
    assert study.best_value == max(t.value for t in study.trials if t.value is not None)
    # macro-F1 của lượt đầu: tính tay trên cùng các fold
    scores = []
    for fit_idx, val_idx in StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE).split(X, y):
        model = classifiers.make_classifier("xgb").fit(X.iloc[fit_idx], y[fit_idx])
        scores.append(f1_score(y[val_idx], model.predict(X.iloc[val_idx]), average="macro",
                               labels=np.unique(y[val_idx])))
    np.testing.assert_allclose(study.trials[0].user_attrs["fold_macro_f1"], scores)
    assert study.trials[0].value == pytest.approx(np.mean(scores))


def test_tune_lap_lai_duoc(study, flows):
    train, _, cols = flows
    again = classifiers.tune("xgb", train[cols], train[config.LABEL_FAMILY], n_trials=4, n_splits=3)
    assert [t.params for t in again.trials] == [t.params for t in study.trials]
    assert [t.value for t in again.trials] == [t.value for t in study.trials]


def test_tune_tham_so_sai(flows):
    train, _, cols = flows
    with pytest.raises(ValueError, match="tune"):
        classifiers.tune("rf", train[cols], train[config.LABEL_FAMILY])
    with pytest.raises(ValueError, match="n_trials"):
        classifiers.tune("xgb", train[cols], train[config.LABEL_FAMILY], n_trials=0)


def test_cot_nhan_theo_kich_ban():
    assert classifiers.target_col("S4") == config.LABEL_BIN                 # S4: hai mạng khác nhau, nhãn nhị phân
    for scenario in ("S1", "S2", "S3-dos"):
        assert classifiers.target_col(scenario) == config.LABEL_FAMILY


def test_tabpfn_ngoai_make_classify_tien_xu_ly_khong_one_hot(flows):
    # A14: tabpfn là mô hình tuỳ chọn, make classify (MODEL_NAMES) không chạy nó
    pytest.importorskip("tabpfn")
    train, test, cols = flows
    assert "tabpfn" in classifiers.OPTIONAL_MODELS and "tabpfn" not in classifiers.MODEL_NAMES
    model = classifiers.make_classifier("tabpfn")
    assert [step for step, _ in model.steps] == ["columns", "model"]
    expected = preprocessing.build_preprocessor(kind="tree", one_hot=False).fit(train[cols]).transform(test[cols])
    got = classifiers.preprocessor(model).fit(train[cols]).transform(test[cols])
    pd.testing.assert_frame_equal(got, expected)
    assert sorted(got.columns) == sorted(cols)                         # không one-hot: đúng các cột đầu vào
    tabpfn = model[-1]
    assert tabpfn.n_estimators == classifiers.TABPFN_PARAMS["n_estimators"]
    assert tabpfn.ignore_pretraining_limits and not tabpfn.balance_probabilities
    assert classifiers.make_classifier("tabpfn", imbalance="class_weight")[-1].balance_probabilities
    assert classifiers.make_classifier("tabpfn", params={"n_estimators": 1})[-1].n_estimators == 1
    assert classifiers.MAX_TRAIN_ROWS["tabpfn"] == 10_000                # giới hạn train của TabPFN v2


def test_tabpfn_du_doan_nhan_ho_tan_cong(flows):
    # Cần trọng số TabPFN v2 trong cache (tải ở lần fit đầu tiên, 29 MB): không có thì bỏ qua, test không tự tải
    pytest.importorskip("tabpfn")
    from pathlib import Path
    model = classifiers.make_classifier("tabpfn", params={"n_estimators": 1})
    if not Path(model[-1].model_path).exists():
        pytest.skip("chưa có trọng số TabPFN v2 trong cache (chạy make tabpfn một lần để tải)")
    train, test, cols = flows
    train, test = train.iloc[:200], test.iloc[:100]                    # TabPFN trên CPU chậm: dữ liệu nhỏ
    model.fit(train[cols], train[config.LABEL_FAMILY])
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    assert set(y_pred) <= set(train[config.LABEL_FAMILY])
    assert score.min() >= 0 and score.max() <= 1
    assert roc_auc_score(test[config.LABEL_BIN], score) > 0.9


def test_ve_duong_cong_hoc():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import plots

    rows = [{"dataset": ds, "model": model, "n_train": n, "seed": seed, "macro_f1": 0.5 + n / 1e5 + seed / 1e3}
            for ds in config.DATASETS for n in (1_000, 3_000, 10_000) for model, seeds in
            (("tabpfn", (42,)), ("xgb", (42, 43, 44))) for seed in seeds]
    rows += [{"dataset": ds, "model": "xgb", "n_train": 400_000, "seed": np.nan, "macro_f1": 0.9}
             for ds in config.DATASETS]                                  # mốc: toàn bộ train
    fig = plots.plot_learning_curve(pd.DataFrame(rows))
    axes = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left") for ax in axes] == list(config.DATASETS)
    labels = {t.get_text() for t in axes[0].texts}
    assert {"TabPFN", "XGBoost", "XGBoost, toàn bộ train (400.000 dòng)"} <= labels
    xgb = [line for line in axes[0].lines if line.get_color() == plots.MODEL_COLORS["xgb"]][0]
    assert list(xgb.get_ydata()) == pytest.approx([0.5 + n / 1e5 + 0.042 for n in (1_000, 3_000, 10_000)])  # seed 42
    assert len(axes[0].collections) == 1                 # dải chỉ cho XGBoost (nhiều seed)
    assert len(fig.legends) == 1
    plt.close(fig)
