"""Kiểm tra phần giải thích mô hình (A9): SHAP theo cột gốc, hướng "là tấn công", lưu và đọc lại."""
import numpy as np
import pandas as pd
import pytest
from helpers import make_flows

from src import config, explain, preprocessing
from src.models import classifiers


def _flows(seed=0):
    """Dữ liệu giả có tín hiệu: flow tấn công có MIN_TTL = 254, Benign có MIN_TTL = 62. 600 dòng train, 200 test."""
    df = make_flows(800, seed=seed, n_duplicates=0)
    attack = df[config.LABEL_BIN] == 1
    df.loc[attack, "MIN_TTL"] = 254
    df.loc[~attack, "MIN_TTL"] = 62
    return df.iloc[:600], df.iloc[600:]


@pytest.fixture(scope="module")
def flows():
    train, test = _flows()
    return train, test, preprocessing.feature_columns(train)


@pytest.fixture(scope="module")
def fitted(flows):
    """xgb nhiều lớp (label_family), xgb nhị phân (label_bin), dt nhiều lớp (đầu ra là xác suất)."""
    train, _, cols = flows
    return {
        "xgb": classifiers.make_classifier("xgb").fit(train[cols], train[config.LABEL_FAMILY]),
        "xgb-bin": classifiers.make_classifier("xgb").fit(train[cols], train[config.LABEL_BIN]),
        "dt": classifiers.make_classifier("dt").fit(train[cols], train[config.LABEL_FAMILY]),
    }


def _margin(model, X):
    Z = classifiers.preprocessor(model).transform(X)
    return model[-1].estimator_.predict(Z, output_margin=True)


def test_shap_theo_cot_goc_cong_ra_dau_ra_tho(fitted, flows):
    _, test, cols = flows
    X = test[cols]
    expl = explain.shap_values(fitted["xgb"], X)
    classes = fitted["xgb"].classes_
    assert expl.feature_names == cols
    assert expl.values.shape == (len(X), len(cols), len(classes))
    assert expl.output_names == [str(c) for c in classes]
    np.testing.assert_array_equal(expl.data, X.to_numpy(dtype=float))
    total = expl.base_values + expl.values.sum(axis=1)
    np.testing.assert_allclose(total, _margin(fitted["xgb"], X), atol=1e-4)

    binary = explain.shap_values(fitted["xgb-bin"], X)
    assert binary.values.shape == (len(X), len(cols)) and binary.output_names is None
    np.testing.assert_allclose(binary.base_values + binary.values.sum(axis=1), _margin(fitted["xgb-bin"], X),
                               atol=1e-4)


def test_cot_one_hot_duoc_cong_lai(fitted, flows):
    import shap

    _, test, cols = flows
    model = fitted["xgb-bin"]
    Z = classifiers.preprocessor(model).transform(test[cols])
    onehot = [c for c in Z.columns if c.startswith("L7_PROTO_")]
    assert len(onehot) >= 2                                   # có one-hot thật để cộng
    raw = shap.TreeExplainer(model[-1].estimator_)(Z)
    expected = raw.values[:, [Z.columns.get_loc(c) for c in onehot]].sum(axis=1)
    expl = explain.shap_values(model, test[cols])
    np.testing.assert_allclose(expl.values[:, cols.index("L7_PROTO")], expected, rtol=1e-6, atol=1e-7)


def test_attack_shap_huong_tan_cong(fitted, flows):
    _, test, cols = flows
    X = test[cols]
    binary = explain.shap_values(fitted["xgb-bin"], X)
    assert explain.attack_shap(binary) is binary              # nhị phân: giữ nguyên

    multi = explain.shap_values(fitted["xgb"], X)
    attack = explain.attack_shap(multi)
    i = multi.output_names.index(config.BENIGN)
    np.testing.assert_array_equal(attack.values, -multi.values[:, :, i])
    np.testing.assert_array_equal(attack.base_values, -multi.base_values[:, i])
    assert attack.feature_names == cols

    # Cây của sklearn: đầu ra là xác suất, nên 1 + base + tổng = attack_score = 1 - P(Benign)
    dt = explain.attack_shap(explain.shap_values(fitted["dt"], X))
    np.testing.assert_allclose(1 + dt.base_values + dt.values.sum(axis=1),
                               classifiers.attack_score(fitted["dt"], X), atol=1e-6)


def test_dac_trung_tin_hieu_dung_dau_va_dung_dau_bang(fitted, flows):
    _, test, cols = flows
    is_attack = test[config.LABEL_BIN].to_numpy() == 1
    for name in ("xgb", "xgb-bin"):
        attack = explain.attack_shap(explain.shap_values(fitted[name], test[cols]))
        assert explain.importance(attack).index[0] == "MIN_TTL"
        ttl = attack.values[:, cols.index("MIN_TTL")]
        assert ttl[is_attack].mean() > 0 > ttl[~is_attack].mean()    # TTL 254 đẩy về phía tấn công


def test_importance_nhieu_lop_la_bang(fitted, flows):
    _, test, cols = flows
    table = explain.importance(explain.shap_values(fitted["xgb"], test[cols]))
    assert list(table.columns) == [str(c) for c in fitted["xgb"].classes_]
    assert sorted(table.index) == sorted(cols)
    assert table.sum(axis=1).is_monotonic_decreasing


def test_qua_max_samples_thi_bao_loi(fitted, flows):
    _, test, cols = flows
    with pytest.raises(ValueError, match="max_samples"):
        explain.shap_values(fitted["xgb"], test[cols], max_samples=10)


def test_luu_va_doc_lai(fitted, flows, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SHAP_DIR", tmp_path)
    _, test, cols = flows
    for name in ("xgb", "xgb-bin"):
        expl = explain.shap_values(fitted[name], test[cols])
        meta = pd.DataFrame({config.ID_COL: test[config.ID_COL].to_numpy(),
                             config.LABEL_FAMILY: test[config.LABEL_FAMILY].astype("category").to_numpy(),
                             "score": np.linspace(0, 1, len(test))})
        path = explain.save_shap(expl, meta, "unsw", "S1", name)
        assert path == tmp_path / f"unsw_S1_{name}.npz"
        got, got_meta = explain.load_shap("unsw", "S1", name)
        np.testing.assert_allclose(got.values, expl.values, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(got.base_values, expl.base_values)
        np.testing.assert_array_equal(got.data, expl.data)
        assert got.feature_names == cols and got.output_names == expl.output_names
        assert list(got_meta.columns) == list(meta.columns)
        assert got_meta[config.LABEL_FAMILY].tolist() == meta[config.LABEL_FAMILY].astype(str).tolist()
        np.testing.assert_array_equal(got_meta[config.ID_COL], meta[config.ID_COL])
    with pytest.raises(ValueError, match="dòng"):
        explain.save_shap(expl, meta.iloc[:5], "unsw", "S1", "xgb")
    with pytest.raises(ValueError):
        explain.shap_path("unsw", "S1", "xgb_tuned")          # dấu gạch dưới chỉ để ngăn cách các phần


def test_ve_beeswarm(fitted, flows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, test, cols = flows
    attack = explain.attack_shap(explain.shap_values(fitted["xgb"], test[cols]))
    fig, ax = plt.subplots()
    explain.plot_beeswarm(attack, ax, max_display=5)
    ticks = [t.get_text() for t in ax.get_yticklabels()]
    assert ticks[0] == f"{len(cols) - 4} đặc trưng còn lại"      # hàng dưới cùng gộp các cột còn lại
    assert ticks[-1] == "MIN_TTL"                                 # quan trọng nhất ở trên cùng
    assert ax.get_xlabel().startswith("SHAP")
    plt.close(fig)


def test_beeswarm_theo_thu_tu_cho_truoc(fitted, flows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, test, cols = flows
    attack = explain.attack_shap(explain.shap_values(fitted["xgb"], test[cols]))
    fig, ax = plt.subplots()
    explain.plot_beeswarm(attack, ax, max_display=4, order=["PROTOCOL", "MIN_TTL"])
    ticks = [t.get_text() for t in ax.get_yticklabels()][::-1]          # từ trên xuống
    assert ticks[:2] == ["PROTOCOL", "MIN_TTL"]
    assert ticks[2] == explain.importance(attack).drop(["PROTOCOL", "MIN_TTL"]).index[0]
    with pytest.raises(ValueError, match="order"):
        explain.plot_beeswarm(attack, ax, order=["KHONG_CO"])
    plt.close(fig)


# ------------------------------------------------------------------ A10: loại bỏ shortcut
def test_cac_cach_bo_nhom():
    groups = list(config.load_yaml("features")["shortcut_candidates"])
    sets = explain.ablation_sets()
    assert list(sets) == [explain.NO_GROUP, *groups, explain.ALL_GROUPS]
    assert sets[explain.NO_GROUP] == () and sets[explain.ALL_GROUPS] == tuple(groups)
    assert all(sets[g] == (g,) for g in groups)
    assert list(explain.ablation_sets(["ttl"])) == [explain.NO_GROUP, "ttl"]      # một nhóm: không có "all"
    for bad in (["khong-co"], [], [explain.ALL_GROUPS]):
        with pytest.raises(ValueError):
            explain.ablation_sets(bad)


def test_shortcut_ablation(flows):
    """Tín hiệu duy nhất là TTL: bỏ nhóm ttl thì mô hình mất khả năng phát hiện, bỏ nhóm port thì gần như không đổi."""
    train, test, cols = flows
    seen = []
    table = explain.shortcut_ablation(train, {"S1": test, "khac": test.iloc[:100]}, groups=("ttl", "port"),
                                      shap_rows=150, callback=seen.append)
    assert list(zip(table["dropped"], table["test"])) == [(d, t) for d in ("none", "ttl", "port", "all")
                                                         for t in ("S1", "khac")]
    assert len(seen) == len(table)                                       # callback sau mỗi dòng
    by = table[table["test"] == "S1"].set_index("dropped")
    assert by.loc["none", "excluded"] == [] and by.loc["none", "n_features"] == len(cols)
    assert by.loc["ttl", "excluded"] == ["MIN_TTL", "MAX_TTL"]
    assert by.loc["all", "excluded"] == ["L4_DST_PORT", "MIN_TTL", "MAX_TTL"]
    assert by.loc["all", "n_features"] == len(cols) - 3

    # Mốc (đủ cột) trùng với make_classifier train thẳng
    model = classifiers.make_classifier("xgb").fit(train[cols], train[config.LABEL_FAMILY])
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    from src import evaluate
    assert by.loc["none", "macro_f1"] == evaluate.evaluate(test[config.LABEL_FAMILY], y_pred, score)["macro_f1"]

    assert by.loc["none", "pr_auc"] > 0.9 and by.loc["port", "pr_auc"] > 0.9
    assert by.loc["ttl", "pr_auc"] < 0.6 and by.loc["all", "pr_auc"] < 0.6
    share = by.loc["none", "shap_share"]
    assert max(share, key=share.get) == "MIN_TTL" and abs(sum(share.values()) - 1) < 1e-3
    assert "MIN_TTL" not in by.loc["ttl", "shap_share"] and len(by.loc["all", "shap_share"]) == len(cols) - 3


def test_shortcut_ablation_lap_lai_tren_tap_con(flows):
    """repeats: mỗi cách bỏ train thêm trên các tập con chung, lần r lấy bằng seed + r; SHAP chỉ ở lần 0."""
    train, test, cols = flows
    table = explain.shortcut_ablation(train, {"S1": test}, groups=("ttl",), shap_rows=150, repeats=2, frac=0.8)
    assert list(zip(table["dropped"], table["repeat"])) == [(d, r) for d in ("none", "ttl") for r in (0, 1, 2)]
    sub = round(0.8 * len(train))
    assert table["n_train"].tolist() == [len(train), sub, sub] * 2
    assert table["shap_share"].notna().tolist() == [True, False, False] * 2

    # Lần 1 của mốc trùng với train thẳng trên train.sample(frac, random_state=seed + 1)
    part = train.sample(frac=0.8, random_state=config.RANDOM_STATE + 1)
    model = classifiers.make_classifier("xgb").fit(part[cols], part[config.LABEL_FAMILY])
    y_pred, score = classifiers.predict_with_score(model, test[cols])
    from src import evaluate
    row = table[(table["dropped"] == "none") & (table["repeat"] == 1)].iloc[0]
    assert row["pr_auc"] == evaluate.evaluate(test[config.LABEL_FAMILY], y_pred, score)["pr_auc"]
    with pytest.raises(ValueError):
        explain.shortcut_ablation(train, {"S1": test}, groups=("ttl",), repeats=1, frac=1.0)
