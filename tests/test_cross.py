"""Kiểm tra S4 trên ba mạng (C8): đúng tập train/test mỗi chiều, quy tắc chuyển mạng, phân loại lối tắt."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import make_flows
from pandas.testing import assert_frame_equal

from src import config, cross, data, explain, preprocessing, splits

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cross_network", ROOT / "scripts" / "07_cross_network.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def make_network(seed: int, n: int = 500) -> pd.DataFrame:
    """Flow giả của một mạng, đủ các cột của mọi nhóm nghi là lối tắt.

    TTL: UNSW và ToN-IoT gắn tấn công với 254, CIC-2018 thì ngược lại. Cửa sổ TCP: mỗi mạng một giá trị riêng cho tấn
    công. IN_BYTES: tấn công nhỏ hơn 1.000 ở mọi mạng. Cổng đích: không liên quan tới nhãn.
    """
    df = make_flows(n, seed=seed, n_duplicates=n // 10).drop(columns="row_id")
    rng = np.random.default_rng(seed)
    attack = df["label_bin"].to_numpy() == 1
    high = attack if seed != 2 else ~attack
    df["MIN_TTL"] = df["MAX_TTL"] = np.where(high, 254, 31)
    window = {1: 1024, 2: 29200, 3: 65535}
    df["TCP_WIN_MAX_IN"] = np.where(attack, window[seed], rng.choice([0, *window.values()], len(df)))
    df["TCP_WIN_MAX_OUT"] = 0
    df["IN_BYTES"] = np.where(attack, rng.integers(40, 1000, len(df)), rng.integers(1000, 5000, len(df)))
    return df


@pytest.fixture(scope="module")
def networks(tmp_path_factory):
    """Ba mạng giả đã lưu như sau bước 1 và 2 (cả S2 của UNSW để đối chiếu)."""
    root = tmp_path_factory.mktemp("ba_mang")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "PROCESSED_DIR", root / "processed")
        mp.setattr(config, "SPLITS_DIR", root / "splits")
        for seed, name in enumerate(cross.NETWORKS, 1):
            df = make_network(seed)
            data.save_processed(df, name)
            df = data.load_processed(name)
            splits.save_split(splits.add_calibration(splits.make_s4(df), df), df, name, "S4")
        df = data.load_processed("unsw")
        splits.save_split(splits.add_calibration(splits.make_s2(df), df), df, "unsw", "S2")
        yield {name: cross.load_network(name) for name in cross.NETWORKS}


# ------------------------------------------------------------------ các chiều, dữ liệu
def test_cac_chieu_train_test():
    assert cross.SOURCES == ("unsw", "cic2018", "toniot", "unsw+cic2018", "unsw+toniot", "cic2018+toniot")
    assert sum(len(cross.targets(s)) for s in cross.NETWORKS) == 6
    for source in cross.SOURCES:
        assert set(cross.members(source)) | set(cross.targets(source)) == set(cross.NETWORKS)
        assert not set(cross.members(source)) & set(cross.targets(source))
    for bad in ("toniot+unsw", "unsw+unsw", "khac"):
        with pytest.raises(ValueError):
            cross.members(bad)
    with pytest.raises(ValueError):
        config.other_dataset("toniot")                      # S4 gốc vẫn chỉ có hai bộ


def test_load_network_dung_cac_dong_cua_s4_goc(networks):
    parts = splits.load_scenario("unsw", "S4")
    frame = networks["unsw"]
    assert set(frame["split"]) == {"train", "cal"}
    for name in ("train", "cal"):
        got = frame[frame["split"] == name].drop(columns="split").reset_index(drop=True)
        assert_frame_equal(got, parts[name].reset_index(drop=True))            # cùng dòng, thứ tự, kiểu dữ liệu
    cic = networks["cic2018"].drop(columns="split")
    assert_frame_equal(cic, parts["test"].reset_index(drop=True))
    assert not splits.duplicated(frame.drop(columns="split")).any()


def test_holdout_trung_tap_test_cua_s2(networks):
    s2 = splits.load_split("unsw", "S2")
    frame = networks["unsw"]
    assert set(frame.loc[splits.holdout(frame), config.ID_COL]) == set(s2.loc[s2["split"] == "test", config.ID_COL])


def test_tap_train_mot_mang_va_hai_mang(networks):
    one = cross.training_set(networks, "unsw")
    assert_frame_equal(one, splits.load_scenario("unsw", "S4")["train"].set_axis(one.index))
    assert "split" not in one

    two = cross.training_set(networks, "unsw+toniot")
    parts = [networks[n][networks[n]["split"] == "train"] for n in ("unsw", "toniot")]
    quota = {k: min((p[config.LABEL_BIN] == k).sum() for p in parts) for k in (0, 1)}
    assert (two[config.LABEL_BIN] == 0).sum() == 2 * quota[0] and (two[config.LABEL_BIN] == 1).sum() == 2 * quota[1]
    features = preprocessing.feature_columns(two)
    keys = [set(p[features].itertuples(index=False, name=None)) for p in parts]
    half = len(two) // 2
    for block, own in zip((two.iloc[:half], two.iloc[half:]), keys):       # nửa đầu của UNSW, nửa sau của ToN-IoT
        assert set(block[features].itertuples(index=False, name=None)) <= own
        assert (block[config.LABEL_BIN] == 1).sum() == quota[1]            # tỉ lệ tấn công của hai mạng bằng nhau


def test_benign_dung_thu_tu_cua_b04(networks):
    parts = splits.load_scenario("unsw", "S4")
    both = pd.concat([parts["train"], parts["cal"]], ignore_index=True)
    expected = both[both[config.LABEL_FAMILY].astype(str) == config.BENIGN].reset_index(drop=True)
    assert_frame_equal(cross.benign(networks["unsw"]), expected)


def test_dem_flow_trung_giua_hai_mang(networks):
    frames = {"unsw": networks["unsw"], "toniot": networks["toniot"]}
    assert cross.overlap(frames)["n_identical"].tolist() == [0, 0]
    copied = networks["unsw"].iloc[:5].copy()
    copied.loc[copied.index[:2], config.LABEL_BIN] = 1 - copied.loc[copied.index[:2], config.LABEL_BIN]
    frames["toniot"] = pd.concat([networks["toniot"], copied], ignore_index=True)
    table = cross.overlap(frames).set_index(["source", "test"])
    row = table.loc[("unsw", "toniot")]
    assert (row["n_test"], row["n_identical"], row["n_same_label"]) == (len(frames["toniot"]), 5, 3)


# ------------------------------------------------------------------ hai bằng chứng
def test_quy_tac_chuyen_mang(networks):
    sets = {**cross.group_columns(networks["unsw"]), "bytes": ["IN_BYTES"]}
    assert sets["ttl"] == ["MIN_TTL", "MAX_TTL"] and set(sets) == {"ttl", "port", "l7", "duration", "window", "bytes"}
    table = cross.rule_transfer(networks, sets, n_jobs=1)
    assert len(table) == len(sets) * (3 * 3 + 3)
    auc = table.set_index(["name", "source", "test"])["roc_auc"]
    assert min(auc["ttl", n, n] for n in cross.NETWORKS) > 0.99
    assert auc["ttl", "unsw", "toniot"] > 0.99 and auc["ttl", "unsw", "cic2018"] < 0.01      # cùng quy tắc; đảo chiều
    assert auc["window", "unsw", "unsw"] > 0.8 and auc["window", "unsw", "cic2018"] < 0.6    # mỗi mạng một giá trị
    assert auc["bytes", "cic2018+toniot", "unsw"] > 0.99
    assert abs(auc["port", "unsw", "cic2018"] - 0.5) < 0.1


def test_gia_tri_pho_bien_nhat(networks):
    table = cross.top_values(networks, ["MIN_TTL", "TCP_WIN_MAX_IN"], k=1).set_index(["network", "label", "column"])
    assert table.loc[("unsw", "tấn công", "MIN_TTL"), "value"] == 254
    assert table.loc[("cic2018", "tấn công", "MIN_TTL"), "value"] == 31
    assert table.loc[("toniot", "tấn công", "TCP_WIN_MAX_IN")].tolist() == [1, 65535, 1.0]


def _runs(source: str, test: str, **values) -> pd.DataFrame:
    """values: {cách bỏ: ROC-AUC của lần 0, 1, 2}."""
    return pd.DataFrame([{"source": source, "test": test, "dropped": d, "repeat": r, "roc_auc": v, "pr_auc": v / 2}
                         for d, vs in values.items() for r, v in enumerate(vs)])


def test_group_effect_so_theo_cap_tren_cung_tap_con():
    runs = pd.concat([_runs("toniot", "unsw", none=(.5, .4, .6), ttl=(.9, .5, .7)),
                      _runs("unsw", "cic2018", none=(.5, .4, .6), ttl=(.9, .5, .7), port=(.5, .3, .5),
                            l7=(.9, .5, .5), window=(.5, .401, .601))])
    table = cross.group_effect(runs).set_index(["source", "dropped"])
    assert list(table.index) == [("unsw", d) for d in ("ttl", "port", "l7", "window")] + [("toniot", "ttl")]
    ttl = table.loc[("unsw", "ttl")]
    assert ttl["roc_auc_base"] == .5 and ttl["roc_auc"] == .9 and ttl["n_repeats"] == 2      # lần 0 chỉ để báo cáo
    assert ttl["roc_auc_diff"] == pytest.approx(.1) and ttl["roc_auc_n_up"] == 2
    assert ttl["pr_auc_diff"] == pytest.approx(.05)
    effects = table.loc["unsw", "effect"].to_dict()
    assert effects == {"ttl": cross.UP, "port": cross.DOWN, "l7": cross.FLAT,                # l7: lần tăng, lần giảm
                       "window": cross.FLAT}                                                # tăng nhưng dưới MIN_EFFECT
    with pytest.raises(ValueError, match="hai dòng"):
        cross.group_effect(pd.concat([runs, runs]))
    with pytest.raises(ValueError, match="lần train khác nhau"):
        cross.group_effect(runs[~((runs["dropped"] == "ttl") & (runs["repeat"] == 2))])


def _verdict(inside: tuple, moved: set[tuple[str, str]]) -> str:
    outside = {(a, b): 0.9 if (a, b) in moved else 0.5 for a in cross.NETWORKS for b in cross.targets(a)}
    return cross.verdict(dict(zip(cross.NETWORKS, inside)), outside)


def test_phan_loai_nhom_cot():
    every = {(a, b) for a in cross.NETWORKS for b in cross.targets(a)}
    assert _verdict((.6, .6, .6), set()) == cross.WEAK
    assert _verdict((.9, .6, .6), set()) == cross.ONE_NETWORK
    assert _verdict((.9, .9, .6), set()) == cross.SYSTEMATIC
    assert _verdict((.9, .9, .9), set()) == cross.SYSTEMATIC
    assert _verdict((.9, .9, .9), every) == cross.SHARED
    assert _verdict((.9, .9, .9), {("unsw", "toniot"), ("toniot", "unsw")}) == cross.ONE_RULE_PER_LAB
    assert _verdict((.9, .9, .9), {("unsw", "cic2018")}) == cross.MIXED
    assert _verdict((.9, .6, .6), {("unsw", "cic2018"), ("unsw", "toniot")}) == cross.MIXED
    assert _verdict((.6, .9, .9), {("unsw", "cic2018")}) == cross.SYSTEMATIC     # UNSW tách kém: bỏ qua quy tắc của nó


# ------------------------------------------------------------------ cả script trên ba mạng giả
def test_script_chay_du_cac_phan(networks, tmp_path, monkeypatch, capsys):
    for name in ("RESULTS_DIR", "PREDS_DIR", "MODELS_DIR", "METRICS_DIR", "FIGURES_DIR", "LOGS_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.split("_")[0].lower())
    monkeypatch.setattr(script, "REPEATS", 1)
    monkeypatch.setattr(script, "SHAP_ROWS", 60)
    monkeypatch.setattr(script.shift, "_ADV_MAX_PER_DOMAIN", 100)
    monkeypatch.setitem(script.classifiers.XGB_PARAMS, "n_estimators", 20)       # hàng chục lần train: cho nhanh

    def run(*args: str) -> None:
        monkeypatch.setattr("sys.argv", ["07_cross_network.py", *args])
        script.main()

    with pytest.raises(SystemExit):
        run("report")                                       # chưa chạy models, ablation
    run("transfer")
    run("shift")
    run("models", "--source", "unsw")
    run("ablation", "--source", "unsw")
    run("ablation", "--source", "unsw")                     # chạy lại (bị ngắt giữa chừng): lấy dòng mới nhất
    run("ablation", "--source", "unsw+toniot")
    run("report")
    for bad in (("models", "--source", "unsw+toniot"), ("transfer", "--source", "unsw")):
        with pytest.raises(SystemExit):
            run(*bad)

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(config.METRICS_DIR / f"c8_{name}.csv")

    models = table("s4-models")
    assert len(models) == 2 * 12 and set(models["test"]) == {"cic2018", "toniot"}
    assert models.set_index("model").loc["hybrid", "roc_auc"].isna().all()                   # hệ lai không có điểm
    groups = list(config.load_yaml("features")["shortcut_candidates"])
    effect = table("ablation")
    assert len(effect) == (2 + 1) * (len(groups) + 1) and (effect["n_repeats"] == 1).all()
    inside = table("in-network")
    assert inside["dropped"].tolist() == [explain.NO_GROUP, *groups, explain.ALL_GROUPS]
    assert inside["roc_auc"].min() > 0.99                                       # còn IN_BYTES: vẫn tách được
    assert set(table("groups")["group"]) == set(groups)
    assert table("two-networks").set_index(["test", "source"]).index.tolist() == \
        [("cic2018", "unsw"), ("cic2018", "unsw+toniot"), ("toniot", "unsw")]
    columns = table("columns").set_index("name")
    assert columns.loc["IN_BYTES", "n_kept"] == 6 and columns.loc["MIN_TTL", "n_reversed"] == 4
    assert {p.name for p in config.FIGURES_DIR.glob("*.png")} == {
        "c8_rule-transfer.png", "c8_s4-models.png", "c8_ablation.png", "c8_ablation-two-networks.png"}
    assert "Đối chiếu kết quả cũ" in capsys.readouterr().out
