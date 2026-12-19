"""Kiểm tra tấn công đối kháng và phòng vệ (A12, A13): chỉ tăng, đúng giới hạn ε, không sửa cột được bảo vệ,
ràng buộc giữa các cột, hai mức threat model, random/greedy trên oracle giả, adversarial training, squeezing."""
import numpy as np
import pandas as pd
import pytest
from helpers import make_flows

from src import attacks, config, plots, preprocessing
from src.models import classifiers

NOT_FEATURES = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "row_id", "Attack", "label_bin", "label_family"]
BINS = list(attacks.SIZE_COLUMNS)


def test_file_rang_buoc_hop_le():
    cons = attacks.load_constraints()
    controllable = cons["attacker_controllable"]
    assert set(controllable.values()) <= {"increase", "increase_int"}
    assert not set(controllable) & set(cons["protected"]), "một cột không thể vừa sửa được vừa được bảo vệ"
    assert not set(controllable) & set(cons["derived"]), "cột dẫn xuất phải tính lại, không sửa trực tiếp"
    assert "FLOW_DURATION_MILLISECONDS" in cons["derived"], "giá trị tràn số: kẻ tấn công không tăng được"


def test_hai_muc_threat_model():
    volume, stack = attacks.load_constraints("volume"), attacks.load_constraints("stack")
    assert volume["attacker_settable"] == {} and attacks.settable_columns(volume) == []
    assert set(stack["attacker_settable"]) == {"initial_ttl", "tcp_window"}
    settable = set(attacks.settable_columns(stack))
    assert settable == {"MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN"}
    assert not settable & (set(stack["protected"]) | set(stack["derived"]) | set(stack["attacker_controllable"]))
    with pytest.raises(ValueError):
        attacks.load_constraints("khac")


def test_project_dung_rang_buoc():
    cons = attacks.load_constraints()
    rng = np.random.default_rng(0)
    x0 = make_flows(200, n_duplicates=0).drop(columns=NOT_FEATURES).astype(float)
    x_adv = x0.copy()
    for col in cons["attacker_controllable"]:
        x_adv[col] = x0[col] * rng.uniform(0.5, 3.0, len(x0))   # có dòng bị giảm, có dòng tăng quá ε
    for col in cons["protected"]:
        x_adv[col] = x0[col] + 1                                  # cố tình sửa cột được bảo vệ

    eps = 0.2
    out = attacks.project(x_adv, x0, eps, cons)
    for col, rule in cons["attacker_controllable"].items():
        assert (out[col] >= x0[col] - 1e-9).all(), f"{col}: không được giảm"
        positive = x0[col] > 0
        assert (out.loc[positive, col] <= x0.loc[positive, col] * (1 + eps) + 1e-6).all(), f"{col}: vượt ε"
        if rule == "increase_int":
            assert (out[col] == np.floor(out[col])).all(), f"{col}: phải là số nguyên"
    for col in cons["protected"]:
        assert (out[col] == x0[col]).all(), f"{col}: cột được bảo vệ bị sửa"


def _three_flows() -> pd.DataFrame:
    """Ba flow có đủ các cột project dùng, FLOW_DURATION_MILLISECONDS như trong dữ liệu (0 hoặc 4 294 967 −
    max(DURATION_IN, DURATION_OUT), có thể nhỏ hơn 1). Dòng 7: đúng công thức nProbe của các cột dẫn xuất. Dòng 8:
    thời lượng 0, MIN_IP_PKT_LEN 0, UDP, không ghi TTL. Dòng 9: chiều về dài hơn chiều gửi, DURATION_IN trên 1 giây,
    gói nhỏ nhất 300 byte, thông lượng lệch công thức (nProbe gộp flow)."""
    x0 = pd.DataFrame({
        "FLOW_DURATION_MILLISECONDS": [4294868, 0, 4292466], "DURATION_IN": [99, 0, 2000], "DURATION_OUT": [0, 0, 2500],
        "IN_BYTES": [10000, 200, 7000], "IN_PKTS": [10, 2, 20], "MIN_IP_PKT_LEN": [40, 0, 300],
        BINS[0]: [2, 2, 0], BINS[1]: [0, 0, 0], BINS[2]: [0, 0, 20], BINS[3]: [8, 0, 0], BINS[4]: [0, 0, 0],
        "SRC_TO_DST_AVG_THROUGHPUT": [800000, 1.6e6, 32000], "SRC_TO_DST_SECOND_BYTES": [10000, 200, 3500],
        "OUT_BYTES": [500, 100, 9000], "OUT_PKTS": [0, 0, 0], "MIN_TTL": [62, 0, 254], "MAX_TTL": [63, 0, 255],
        "TCP_WIN_MAX_IN": [16383, 0, 8192], "PROTOCOL": [6, 17, 6],
    }, index=[7, 8, 9]).astype(float)
    return x0


def test_project_rang_buoc_giua_cac_cot():
    x0 = _three_flows()
    x_adv = x0.copy()
    x_adv["DURATION_IN"] = x0["DURATION_IN"] * 1.5
    x_adv["IN_PKTS"] = x0["IN_PKTS"] + 5
    x_adv["OUT_BYTES"] += 100                       # cột của máy nạn nhân: phải giữ nguyên
    x_adv["MIN_TTL"] = 31                           # threat "volume": TTL phải giữ nguyên
    out = attacks.project(x_adv, x0, 0.5, attacks.load_constraints("volume"))
    assert out.index.equals(x0.index)
    # Độ trễ chèn vào chiều gửi (số nguyên ms): flow dài thêm bao nhiêu thì giá trị tràn số giảm bấy nhiêu. Dòng 9:
    # chiều về dài 2500 ms nên flow chỉ dài thêm 3000 − 2500 = 500 ms
    np.testing.assert_array_equal(out["DURATION_IN"], [148, 0, 3000])
    np.testing.assert_array_equal(out["FLOW_DURATION_MILLISECONDS"], [4294868 - 49, 0, 4292466 - 500])
    # Gói thêm mang ít nhất MIN_IP_PKT_LEN byte (40 khi cột này bằng 0), trong giới hạn ε của IN_BYTES
    np.testing.assert_array_equal(out["IN_PKTS"], [15, 3, 25])
    np.testing.assert_array_equal(out["IN_BYTES"], [10200, 240, 8500])
    np.testing.assert_array_equal(out[BINS[0]], [7, 3, 0])
    np.testing.assert_array_equal(out[BINS[2]], [0, 0, 25])       # gói 300 byte: cột 256–512
    # Cột dẫn xuất: dòng 7, 8 đúng công thức (8000 · ⌊10200 / 149⌋, 8000 · 240; SECOND_BYTES = IN_BYTES). Dòng 9
    # lệch công thức giữ hệ số lệch: 32000 · 8500/7000 · 2001/3001 ≈ 25 908 → bội 8000 gần nhất; 3500 · 8500/7000 ·
    # 2000/3000 ≈ 2 833,3 → 2 833
    np.testing.assert_array_equal(out["SRC_TO_DST_AVG_THROUGHPUT"], [8000 * 68, 8000 * 240, 24000])
    np.testing.assert_array_equal(out["SRC_TO_DST_SECOND_BYTES"], [10200, 240, 2833])
    for col in ("OUT_BYTES", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "PROTOCOL", "MIN_IP_PKT_LEN"):
        assert (out[col] == x0[col]).all(), col
    # ε = 0: không đổi gì
    pd.testing.assert_frame_equal(attacks.project(x_adv, x0, 0.0), x0)
    with pytest.raises(ValueError):
        attacks.project(x_adv.iloc[:2], x0, 0.1)


def test_project_threat_stack():
    x0 = _three_flows()
    x_adv = x0.copy()
    x_adv["MIN_TTL"] = [30, 50, 31]
    x_adv["TCP_WIN_MAX_IN"] = [65535, 65535, 70000]
    out = attacks.project(x_adv, x0, 0.0, attacks.load_constraints("stack"))
    np.testing.assert_allclose(out["MIN_TTL"], [30, 0, 31])       # dòng không ghi TTL giữ nguyên
    np.testing.assert_allclose(out["MAX_TTL"], [31, 0, 32])       # dịch cùng một lượng với MIN_TTL
    np.testing.assert_allclose(out["TCP_WIN_MAX_IN"], [65535, 0, 65535])   # flow UDP giữ nguyên; tối đa 65535
    kept = attacks.project(x_adv, x0, 0.0, attacks.load_constraints("volume"))
    pd.testing.assert_frame_equal(kept, x0)


def test_ttl_ban_dau():
    min_ttl = np.array([62, 254, 128, 31])
    defaults = [32, 64, 128, 255]
    np.testing.assert_array_equal(attacks.ttl_for_initial(min_ttl, 32, defaults), [30, 31, 32, 31])
    np.testing.assert_array_equal(attacks.ttl_for_initial(min_ttl, 128, defaults), [126, 127, 128, 127])


def _bytes_oracle(threshold=11500):
    """Oracle giả: phát hiện khi IN_BYTES < threshold; score giảm khi IN_BYTES tăng."""
    def oracle(X):
        return X["IN_BYTES"].to_numpy() < threshold, 20000 - X["IN_BYTES"].to_numpy()
    return oracle


def _bytes_flows(n=40) -> pd.DataFrame:
    x0 = pd.concat([_three_flows().iloc[[0]]] * n, ignore_index=True)
    x0.loc[0, "IN_BYTES"] = 12000                   # flow này đã không bị phát hiện từ đầu
    return x0


def test_greedy_attack_tren_oracle_gia():
    x0 = _bytes_flows()
    oracle = _bytes_oracle()
    x_adv, evaded, queries = attacks.greedy_attack(oracle, x0, 0.2)
    assert evaded.all()                              # cần tăng 15% IN_BYTES, ε = 0,2 cho phép
    assert queries[0] == 1                           # flow 0 không bị phát hiện: chỉ hỏi một lần
    assert (x_adv["IN_BYTES"].iloc[1:] >= 11500).all() and (x_adv["IN_BYTES"] <= x0["IN_BYTES"] * 1.2).all()
    pd.testing.assert_frame_equal(attacks.project(x_adv, x0, 0.2), x_adv)   # kết quả nằm trong miền hợp lệ
    # ε = 0,1 không đủ: không né được, dừng khi hết bước làm score giảm
    x_adv, evaded, queries = attacks.greedy_attack(oracle, x0, 0.1)
    assert evaded.sum() == 1 and (queries[1:] > 1).all() and (queries <= 1 + 20 * (3 * 4 + 1)).all()
    np.testing.assert_array_equal(x_adv["IN_BYTES"].iloc[1:], 11000)
    # ε = 0 với threat "volume": không có bước nào
    _, evaded, queries = attacks.greedy_attack(oracle, x0, 0.0)
    assert evaded.sum() == 1 and (queries == 1).all()


def test_random_attack_tren_oracle_gia():
    x0 = _bytes_flows()
    oracle = _bytes_oracle()
    first = attacks.random_attack(oracle, x0, 0.2, n_tries=50, seed=0)
    again = attacks.random_attack(oracle, x0, 0.2, n_tries=50, seed=0)
    pd.testing.assert_frame_equal(first[0], again[0])                        # cùng seed, cùng kết quả
    x_adv, evaded, queries = first
    assert evaded.mean() > 0.9 and (queries <= 51).all() and queries[0] == 1
    assert (x_adv.loc[evaded, "IN_BYTES"] >= 11500).all()
    _, evaded, _ = attacks.random_attack(oracle, x0, 0.1)
    assert evaded.sum() == 1
    _, evaded, queries = attacks.random_attack(oracle, x0, 0.0)
    assert evaded.sum() == 1 and (queries == 1).all()


def test_threat_stack_doi_ttl():
    x0 = pd.concat([_three_flows().iloc[[2]]] * 5, ignore_index=True)       # MIN_TTL 254

    def oracle(X):                                   # phát hiện khi TTL lớn
        return X["MIN_TTL"].to_numpy() > 100, X["MIN_TTL"].to_numpy()

    _, evaded, _ = attacks.greedy_attack(oracle, x0, 0.0, attacks.load_constraints("volume"))
    assert not evaded.any()
    x_adv, evaded, queries = attacks.greedy_attack(oracle, x0, 0.0, attacks.load_constraints("stack"))
    assert evaded.all() and (x_adv["MIN_TTL"] == 31).all() and (x_adv["MAX_TTL"] == 32).all()
    assert (queries == 1 + 3 + 4).all()             # flow gốc, 3 TTL ban đầu khác, 4 cửa sổ TCP khác 8192
    _, evaded, _ = attacks.random_attack(oracle, x0, 0.0, attacks.load_constraints("stack"))
    assert evaded.all()


def _ttl_flows(seed=0):
    """Dữ liệu giả có lối tắt: flow tấn công có MIN_TTL 254, Benign 62 (như test_explain)."""
    df = make_flows(600, seed=seed, n_duplicates=0)
    attack = df[config.LABEL_BIN] == 1
    df.loc[attack, "MIN_TTL"], df.loc[attack, "MAX_TTL"] = 254, 255
    df.loc[~attack, "MIN_TTL"], df.loc[~attack, "MAX_TTL"] = 62, 63
    return df


def test_model_oracle():
    df = _ttl_flows()
    cols = preprocessing.feature_columns(df)
    model = classifiers.make_classifier("dt").fit(df[cols], df[config.LABEL_FAMILY])
    detected, score = attacks.model_oracle(model)(df[cols])
    np.testing.assert_array_equal(detected, model.predict(df[cols]) != config.BENIGN)
    np.testing.assert_allclose(score, classifiers.attack_score(model, df[cols]))
    sub = [c for c in cols if c != "L4_DST_PORT"]   # oracle chỉ đưa vào mô hình các cột nó nhận
    model = classifiers.make_classifier("dt").fit(df[sub], df[config.LABEL_FAMILY])
    detected, _ = attacks.model_oracle(model, sub)(df[cols])
    np.testing.assert_array_equal(detected, model.predict(df[sub]) != config.BENIGN)


def test_adversarial_training_va_doi_chung():
    df = _ttl_flows()
    cols = preprocessing.feature_columns(df)
    X, y = df[cols], df[config.LABEL_FAMILY]
    stack = attacks.load_constraints("stack")

    def make_model():
        return classifiers.make_classifier("dt")

    def attack(model, X_attack):
        return attacks.greedy_attack(attacks.model_oracle(model), X_attack, 0.2, stack)

    seen = []
    rounds = attacks.adversarial_training(make_model, X, y, attack, rounds=2, n_flows=40, callback=seen.append)
    assert [r["round"] for r in rounds] == [0, 1, 2] and len(seen) == 3
    assert rounds[0]["n_added"] == 0 and rounds[0]["fit_seconds"] > 0
    assert all(r["fit_seconds"] > 0 and r["attack_seconds"] > 0 for r in rounds[1:])
    assert rounds[1]["n_evaded"] > 0                 # mô hình vòng 0 chỉ dựa vào TTL nên bị né
    assert rounds[2]["n_added"] == rounds[1]["n_evaded"] + rounds[2]["n_evaded"]
    for r in rounds[1:]:
        assert len(r["added_X"]) == r["n_evaded"] == len(r["added_y"]) and r["n_attacked"] <= 40
        assert (r["added_y"] != config.BENIGN).all()
        original = X.loc[r["added_X"].index]
        assert (r["added_X"]["IN_BYTES"] <= original["IN_BYTES"] * 1.2 + 1e-9).all()
        r["model"].predict(X.iloc[:5])

    counts = [r["n_evaded"] for r in rounds[1:]]
    noise = attacks.noise_augmentation(make_model, X, y, counts, 0.2, stack, initial_model=rounds[0]["model"])
    assert [r["n_added"] for r in noise] == [0, counts[0], counts[0] + counts[1]]
    assert noise[0]["model"] is rounds[0]["model"] and noise[0]["fit_seconds"] == 0   # vòng 0 dùng lại, không fit
    again = attacks.adversarial_training(make_model, X, y, attack, rounds=1, n_flows=40,
                                         initial_model=rounds[0]["model"])
    assert again[1]["n_evaded"] == rounds[1]["n_evaded"]                            # cùng seed, cùng kết quả
    for r in noise[1:]:
        assert (r["added_y"] != config.BENIGN).all()
        pd.testing.assert_frame_equal(attacks.project(r["added_X"], X.loc[r["added_X"].index], 0.2, stack),
                                      r["added_X"])  # nằm trong cùng miền ràng buộc


def test_kiem_tra_cot_dan_xuat():
    x0 = _three_flows()
    table = attacks.check_derived(x0)
    # SECOND_BYTES chỉ xét DURATION_IN < 1 s; FLOW_DURATION_MILLISECONDS = 0 chỉ xét dòng thời lượng 0
    assert table["rows"].tolist() == [3, 2, 1, 2, 3, 3, 3, 3]
    assert table["share"].iloc[0] == 2 / 3                        # dòng 9 lệch công thức thông lượng
    assert table["share"].iloc[1:7].tolist() == [1.0] * 6
    assert table["share"].iloc[7] == 1 / 3                        # DURATION_IN = 0
    x0.loc[7, "SRC_TO_DST_SECOND_BYTES"] = 20000
    x0.loc[8, "IN_BYTES"] = 200.5
    x0.loc[9, "FLOW_DURATION_MILLISECONDS"] = 4292000
    table = attacks.check_derived(x0)
    assert table["share"].iloc[1] == 0.0 and table["share"].iloc[3] == 1 / 2 and table["share"].iloc[4] == 2 / 3


def test_squeeze():
    X = pd.DataFrame({"IN_BYTES": [0, 1, 2, 3, 7, 9, 1000], "OUT_BYTES": [5] * 7}, dtype=float)
    out = attacks.squeeze(X, ["IN_BYTES", "KHONG_CO"])
    np.testing.assert_array_equal(out["IN_BYTES"], [0, 1, 1, 3, 7, 7, 511])
    assert (out["OUT_BYTES"] == 5).all()             # cột không được chọn giữ nguyên
    np.testing.assert_array_equal(attacks.squeeze(X, ["IN_BYTES"], base=10)["IN_BYTES"], [0, 0, 0, 0, 0, 9, 999])
    with pytest.raises(ValueError):
        attacks.squeeze(X, ["IN_BYTES"], base=1)

    df = _ttl_flows()
    cols = preprocessing.feature_columns(df)
    squeezed = ["IN_BYTES", "IN_PKTS", "DURATION_IN"]
    model = attacks.make_squeezed(classifiers.make_classifier("dt"), squeezed).fit(df[cols], df[config.LABEL_FAMILY])
    manual = classifiers.make_classifier("dt").fit(attacks.squeeze(df[cols], squeezed), df[config.LABEL_FAMILY])
    np.testing.assert_array_equal(model.predict(df[cols]), manual.predict(attacks.squeeze(df[cols], squeezed)))
    labels, score = classifiers.predict_with_score(model, df[cols])
    assert len(labels) == len(df) and np.isfinite(score).all()


def test_ve_recall_theo_eps():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [{"dataset": ds, "threat": threat, "model": model, "attack": attack, "eps": eps,
             "recall": 1 - eps * (0.5 if attack == "greedy" else 0.2)}
            for ds in config.DATASETS for threat in ("volume", "stack") for model in ("svm", "rf", "xgb")
            for attack in ("random", "greedy") for eps in (0.0, 0.1, 0.5)]
    fig = plots.plot_recall_vs_eps(pd.DataFrame(rows), threat_names={"volume": "chỉ tăng", "stack": "thêm TTL"})
    axes = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert len(axes) == 4 and axes[1].get_title(loc="left").endswith("thêm TTL")
    labels = {t.get_text() for t in axes[0].texts}
    assert {"SVM", "RF", "XGBoost"} <= labels        # tên mô hình ở cuối đường greedy
    assert len(axes[0].lines) == 6                   # 3 mô hình × 2 cách tấn công
    plt.close(fig)


def test_ve_phong_ve():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    defenses = [("baseline", 0), ("adversarial-training", 1), ("adversarial-training", 2), ("noise", 1), ("squeeze", 0)]
    table = pd.DataFrame([{"dataset": ds, "defense": d, "round": r, "fpr": 0.001 * (k + 1), "recall_stack_0.2": 0.2 * k}
                          for ds in config.DATASETS for k, (d, r) in enumerate(defenses)])
    fig = plots.plot_defenses(table, "recall_stack_0.2")
    assert len(fig.axes) == 4
    ticks = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert ticks[0] == "mô hình gốc" and ticks[2] == "adversarial training · vòng 2"
    assert len(fig.axes[0].patches) == len(defenses)
    plt.close(fig)
    with pytest.raises(ValueError):                  # hai bộ phải có cùng các mô hình
        plots.plot_defenses(table.iloc[:-1], "recall_stack_0.2")
