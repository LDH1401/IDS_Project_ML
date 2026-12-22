"""Kiểm tra bộ phát hiện bất thường (B5) và Conformal p-value (B11)."""
import numpy as np
import pytest
from helpers import make_flows
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src import config, conformal, preprocessing
from src.models import anomaly


def test_kmeans_detector_khoang_cach_euclid():
    det = anomaly.KMeansDetector(n_clusters=2, random_state=0)
    with pytest.raises(NotFittedError):
        check_is_fitted(det)

    X_train = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]], dtype=float)
    det.fit(X_train)
    X_test = np.array([[0.0, 0.0], [3.0, 4.0], [10.0, 2.0]], dtype=float)
    # score_samples trả về −khoảng cách tới tâm gần nhất
    np.testing.assert_allclose(det.score_samples(X_test), [0.0, -5.0, -2.0], atol=1e-5)
    np.testing.assert_allclose(anomaly.anomaly_score(det, X_test), [0.0, 5.0, 2.0], atol=1e-5)


@pytest.mark.parametrize("name", anomaly.MODEL_NAMES)
def test_make_detector_fit_va_cham_diem_ngoai_lai(name):
    df = make_flows(350, seed=42, n_duplicates=0)
    cols = preprocessing.feature_columns(df)
    benign = df[df[config.LABEL_BIN] == 0][cols].reset_index(drop=True)
    X_train = benign.iloc[:200]
    X_normal = benign.iloc[200:]

    # Tạo điểm ngoại lai cực đoan (gấp 10.000 lần lưu lượng bình thường)
    X_outlier = X_normal.copy()
    X_outlier["IN_BYTES"] = 1e9
    X_outlier["OUT_BYTES"] = 1e9
    X_outlier["IN_PKTS"] = 1e6
    X_outlier["FLOW_DURATION_MILLISECONDS"] = 4_294_000

    det = anomaly.make_detector(name, seed=config.RANDOM_STATE)
    with pytest.raises(NotFittedError):
        check_is_fitted(det)

    det.fit(X_train)
    s_norm = anomaly.anomaly_score(det, X_normal)
    s_out = anomaly.anomaly_score(det, X_outlier)

    assert s_norm.shape == (len(X_normal),)
    assert s_out.shape == (len(X_outlier),)
    assert np.isfinite(s_norm).all() and np.isfinite(s_out).all()
    assert float(np.median(s_out)) > float(np.median(s_norm))


def test_make_detector_ten_la_bao_loi():
    with pytest.raises(ValueError):
        anomaly.make_detector("unknown_detector")


def _ocsvm_benign():
    df = make_flows(700, seed=1, n_duplicates=0)
    cols = preprocessing.feature_columns(df)
    benign = df[df[config.LABEL_BIN] == 0][cols].reset_index(drop=True)
    return benign.iloc[:350], benign.iloc[350:]


def test_ocsvm_it_dong_cho_dung_diem_nhu_truoc_c6():
    """Không quá OCSVM_MAX_TRAIN_ROWS dòng: fit trên mọi dòng như pipeline trước C6; chấm theo lô chỉ lệch ở mức
    làm tròn.

    Lô rất nhỏ (ở đây 7 dòng) có thể lệch ở chữ số cuối vì BLAS dùng nhánh tính khác; lô thật (200.000 dòng) cho
    điểm giống hệt bản cũ trên dữ liệu thật (C6, so cả 11 kịch bản UNSW S2–S4 và mẫu CIC-2018).
    """
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import SGDOneClassSVM
    from sklearn.pipeline import Pipeline

    X_train, X_test = _ocsvm_benign()
    old = Pipeline([
        ("preprocess", preprocessing.build_preprocessor(kind="distance", seed=config.RANDOM_STATE)),
        ("detector", Pipeline([
            ("nystroem", Nystroem(kernel="rbf", n_components=300, random_state=config.RANDOM_STATE)),
            ("sgd_ocsvm", SGDOneClassSVM(nu=0.05, random_state=config.RANDOM_STATE)),
        ])),
    ]).fit(X_train)
    new = anomaly.make_detector("ocsvm", seed=config.RANDOM_STATE)
    new[-1].set_params(batch_size=7)            # nhiều lô, lô cuối lẻ
    new.fit(X_train)
    np.testing.assert_allclose(anomaly.anomaly_score(new, X_test), anomaly.anomaly_score(old, X_test),
                               rtol=1e-12, atol=1e-12)


def test_ocsvm_nhieu_dong_thi_fit_tren_mau():
    X_train, X_test = _ocsvm_benign()
    det = anomaly.make_detector("ocsvm", seed=config.RANDOM_STATE)
    det[-1].set_params(max_samples=120)
    with pytest.warns(UserWarning, match="n_components"):    # ít dòng hơn 300: Nystroem lấy mọi dòng fit làm tâm
        det.fit(X_train)
    assert det[-1].estimator_["nystroem"].components_.shape[0] == 120
    scores = anomaly.anomaly_score(det, X_test)
    assert scores.shape == (len(X_test),) and np.isfinite(scores).all()


def test_conformal_pvalues_va_alert():
    cal = np.array([1.0, 2.0, 2.0, 5.0])       # n = 4
    test = np.array([0.5, 2.0, 3.0, 6.0])
    # p(x) = (1 + #{s_i >= s(x)}) / (n + 1):
    # 0.5 -> (1 + 4)/5 = 1.0
    # 2.0 -> (1 + 3)/5 = 0.8
    # 3.0 -> (1 + 1)/5 = 0.4
    # 6.0 -> (1 + 0)/5 = 0.2
    p = conformal.conformal_pvalues(cal, test)
    np.testing.assert_allclose(p, [1.0, 0.8, 0.4, 0.2])

    assert conformal.alert(p, alpha=0.2).tolist() == [False, False, False, True]
    assert conformal.alert(p, alpha=0.4).tolist() == [False, False, True, True]


def test_conformal_dam_bao_fpr_khi_cung_phan_phoi():
    rng = np.random.default_rng(123)
    cal = rng.normal(size=5_000)
    test = rng.normal(size=5_000)
    p = conformal.conformal_pvalues(cal, test)
    fpr = float(conformal.alert(p, alpha=0.01).mean())
    assert fpr <= 0.02


def test_conformal_dau_vao_sai_bao_loi():
    with pytest.raises(ValueError):
        conformal.conformal_pvalues([], [1.0])
    with pytest.raises(ValueError):
        conformal.conformal_pvalues([1.0, np.nan], [1.0])
    with pytest.raises(ValueError):
        conformal.alert([0.01], alpha=0.0)


def test_ve_ti_le_bat_lai():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from src import plots

    rows = [{"dataset": ds, "detector": det, "n_evaded": 1_000 if ds == "unsw" else 917,
             "alert_before_evaded": 0.2, "recapture_rate": after}
            for ds in config.DATASETS for det, after in (("iforest", 0.039), ("lof", 0.43))]
    fig = plots.plot_recapture(pd.DataFrame(rows), {"unsw": "UNSW"}, {"iforest": "Isolation Forest"}, alpha=0.01)
    axes = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left") for ax in axes] == ["UNSW · 1.000 flow đã né bộ phân loại",
                                                         "cic2018 · 917 flow đã né bộ phân loại"]
    assert [t.get_text() for t in axes[0].get_yticklabels()] == ["Isolation Forest", "lof"]
    assert [t.get_text() for t in axes[0].texts] == ["3,9%", "43,0%"]      # nhãn ghi tỉ lệ sau khi bị sửa
    assert len(fig.legends[0].get_texts()) == 3
    plt.close(fig)


def test_autoencoder_ngoai_model_names_va_cham_diem_ngoai_lai():
    pytest.importorskip("torch")
    assert "autoencoder" in anomaly.OPTIONAL_MODELS
    assert "autoencoder" not in anomaly.MODEL_NAMES

    df = make_flows(350, seed=42, n_duplicates=0)
    cols = preprocessing.feature_columns(df)
    benign = df[df[config.LABEL_BIN] == 0][cols].reset_index(drop=True)
    X_train = benign.iloc[:200]
    X_normal = benign.iloc[200:]

    X_outlier = X_normal.copy()
    X_outlier["IN_BYTES"] = 1e9
    X_outlier["OUT_BYTES"] = 1e9
    X_outlier["IN_PKTS"] = 1e6
    X_outlier["FLOW_DURATION_MILLISECONDS"] = 4_294_000

    det = anomaly.make_detector("autoencoder", seed=config.RANDOM_STATE)
    det[-1].set_params(epochs=6, batch_size=64)
    with pytest.raises(NotFittedError):
        check_is_fitted(det[-1])

    det.fit(X_train)
    assert det[-1].best_epoch_ >= 1
    assert len(det[-1].train_losses_) >= 1
    assert len(det[-1].val_losses_) == len(det[-1].train_losses_)

    s_norm = anomaly.anomaly_score(det, X_normal)
    s_out = anomaly.anomaly_score(det, X_outlier)
    assert s_norm.shape == (len(X_normal),)
    assert s_out.shape == (len(X_outlier),)
    assert np.isfinite(s_norm).all() and np.isfinite(s_out).all()
    assert float(np.median(s_out)) > float(np.median(s_norm))


def test_autoencoder_diem_scaled_doi_sau_khi_fit_va_giam_learning_rate():
    pytest.importorskip("torch")
    df = make_flows(350, seed=42, n_duplicates=0)
    cols = preprocessing.feature_columns(df)
    benign = df[df[config.LABEL_BIN] == 0][cols].reset_index(drop=True)
    det = anomaly.make_detector("autoencoder", seed=config.RANDOM_STATE)
    det[-1].set_params(epochs=6, batch_size=64, patience=0, lr_patience=1, max_samples=None, device="cpu",
                       score="scaled")
    det.fit(benign)
    ae = det[-1]
    assert ae.device_ == "cpu"
    assert ae.n_train_samples_ == len(benign) - round(len(benign) * ae.val_fraction)    # max_samples=None: mọi dòng
    assert len(ae.lrs_) == len(ae.train_losses_) == 6 and ae.lrs_[0] == ae.lr
    assert all(ae.lr / 64 <= lr <= ae.lr for lr in ae.lrs_)
    assert ae.feature_mse_.shape == (ae.input_dim_,) and (ae.feature_mse_ >= 0).all()
    scaled = anomaly.anomaly_score(det, benign)
    ae.set_params(score="mse")                                         # đổi kiểu điểm không cần train lại
    mse = anomaly.anomaly_score(det, benign)
    assert np.isfinite(scaled).all() and not np.allclose(scaled, mse)
    ae.set_params(score="khong-co")
    with pytest.raises(ValueError, match="score"):
        anomaly.anomaly_score(det, benign)


def test_torch_device():
    torch = pytest.importorskip("torch")
    assert str(anomaly.torch_device("cpu")) == "cpu"
    assert str(anomaly.torch_device("auto")) == ("cuda" if torch.cuda.is_available() else "cpu")
    with pytest.raises(ValueError, match="device"):
        anomaly.torch_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="GPU"):
            anomaly.torch_device("cuda")
