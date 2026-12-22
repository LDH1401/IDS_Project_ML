"""Kiểm tra phần dùng chung của scripts/03_run_tabpfn.py (A14) và scripts/04_run_autoencoder.py (B14): kế hoạch
train, tập con mỗi lượt ensemble của TabPFN, chạy tiếp sau khi bị ngắt, chọn cấu hình Autoencoder chỉ bằng dữ liệu
train."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import make_flows

from src import config, preprocessing
from src.models import classifiers

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tabpfn_script = _load("run_tabpfn", "03_run_tabpfn.py")
ae_script = _load("run_autoencoder", "04_run_autoencoder.py")


def test_tabpfn_profile_cpu_giu_cach_chay_c6_profile_gpu_cham_ca_tap_test():
    cpu, gpu = tabpfn_script.PROFILES["cpu"], tabpfn_script.PROFILES["gpu"]
    assert cpu["sizes"] == (1_000, 3_000, 10_000) and cpu["test_rows"] == 5_000 and cpu["tabpfn_repeats"] == 1
    assert cpu["n_estimators"] == classifiers.TABPFN_PARAMS["n_estimators"] and cpu["check_size"] == "min"
    assert gpu["test_rows"] == 0 and gpu["check_size"] == "max"          # cả tập test; kiểm tra ensemble ở cỡ lớn nhất
    assert gpu["n_estimators"] < gpu["check_estimators"] and 1 < gpu["tabpfn_repeats"] <= tabpfn_script.REPEATS
    assert max(gpu["sizes"]) > tabpfn_script.CONTEXT_ROWS == classifiers.MAX_TRAIN_ROWS["tabpfn"]


def test_tabpfn_ke_hoach_train():
    seeds = range(config.RANDOM_STATE, config.RANDOM_STATE + 3)
    one = tabpfn_script.plan([100, 200], repeats=3, tabpfn_repeats=1)          # như C6: TabPFN chỉ ở seed đầu
    assert one == [(n, s, m) for n in (100, 200) for s in seeds for m in ("tabpfn", "xgb")
                   if m == "xgb" or s == config.RANDOM_STATE]
    every = tabpfn_script.plan([100], repeats=3, tabpfn_repeats=3)
    assert every == [(100, s, m) for s in seeds for m in ("tabpfn", "xgb")]


def test_tabpfn_moi_luot_ensemble_mot_tap_con_phan_tang(monkeypatch):
    monkeypatch.setattr(tabpfn_script, "CONTEXT_ROWS", 100)
    train = make_flows(900, seed=1, n_duplicates=0).set_index(np.arange(5000, 5900))      # index không phải vị trí
    params, logged = tabpfn_script.tabpfn_params(train.iloc[:80], 4, 42, "cpu", "CPU")
    assert "inference_config" not in params and logged["context_rows"] == 80              # vừa giới hạn: không chia
    params, logged = tabpfn_script.tabpfn_params(train, 4, 42, "cpu", "CPU")
    subsets = params["inference_config"]["SUBSAMPLE_SAMPLES"]
    assert params["n_estimators"] == 4 and len(subsets) == 4 and logged["context_rows"] == 100
    json.dumps(logged)                                                       # nhật ký không chứa mảng chỉ số
    for rows in subsets:
        assert len(rows) == len(set(rows)) == 100 and rows.min() >= 0 and rows.max() < len(train)
        counts = train.iloc[rows][config.LABEL_FAMILY].value_counts()
        assert set(counts.index) == set(train[config.LABEL_FAMILY]) and counts.min() >= 10      # mỗi họ ≥ 10%
    assert len({tuple(rows) for rows in subsets}) == 4                        # mỗi lượt một tập con khác
    again = tabpfn_script.tabpfn_params(train, 4, 42, "cpu", "CPU")[0]["inference_config"]["SUBSAMPLE_SAMPLES"]
    assert all(np.array_equal(a, b) for a, b in zip(subsets, again))         # cùng seed: cùng tập con


def _flows_with_ids(n: int, seed: int) -> pd.DataFrame:
    return make_flows(n, seed=seed, n_duplicates=0).assign(**{config.ID_COL: np.arange(n)})


def test_tabpfn_dau_van_tay_du_lieu():
    flows = _flows_with_ids(300, seed=2)
    train, test = flows.iloc[:200], flows.iloc[200:]
    key = tabpfn_script.data_key(train, test)
    assert key == tabpfn_script.data_key(train.sample(frac=1, random_state=0), test)    # không phụ thuộc thứ tự dòng
    assert key != tabpfn_script.data_key(train.iloc[1:], test)
    assert key != tabpfn_script.data_key(train, test.iloc[1:])


SETTINGS = {"sizes": [100, 300], "test_rows": 150, "n_estimators": 2, "tabpfn_repeats": 2, "repeats": 3,
            "check_estimators": 4, "check_size": "max", "chunk_rows": 1_000}


def _run_fake(monkeypatch, out: Path, fail_at: int | None = None) -> list:
    """Chạy run() của 03_run_tabpfn.py trên dữ liệu giả, ghi bảng vào out: fit_score là bản giả (điểm suy từ đúng
    tập train con và số lượt ensemble), lần gọi thứ fail_at ném lỗi như bị ngắt. Trả về các lần gọi fit_score."""
    flows = _flows_with_ids(1500, seed=3)
    scenario = {"train": flows.iloc[:1200], "cal": None, "test": flows.iloc[1200:]}
    calls = []

    def fake_fit_score(name, train, test, cols, params=None, chunk_rows=0):
        n_estimators = (params or {}).get("n_estimators", 0)
        calls.append((name, len(train), n_estimators))
        if len(calls) == fail_at:
            raise RuntimeError("bị ngắt")
        v = (int(train[config.ID_COL].sum()) + 7 * n_estimators) % 997 / 997
        per_class = {f: {"precision": v, "recall": v, "f1": v, "support": int(c)}
                     for f, c in test[config.LABEL_FAMILY].value_counts().items()}
        return {"macro_f1": v, "detection_rate": v, "fpr": 1 - v, "pr_auc": v, "fpr_at_dr95": 1 - v,
                "fit_seconds": 0.0, "predict_seconds": 0.0, "per_class": per_class}

    out.mkdir(exist_ok=True)
    monkeypatch.setattr(config, "METRICS_DIR", out)
    monkeypatch.setattr(tabpfn_script, "CONTEXT_ROWS", 200)                  # cỡ 300 chia tập con mỗi lượt ensemble
    monkeypatch.setattr(tabpfn_script.splits, "load_scenario", lambda dataset, scenario_name: scenario)
    monkeypatch.setattr(tabpfn_script.tracking, "log_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(tabpfn_script, "fit_score", fake_fit_score)
    if fail_at is None:
        tabpfn_script.run("unsw", SETTINGS, "cpu", "CPU")
    else:
        with pytest.raises(RuntimeError, match="bị ngắt"):
            tabpfn_script.run("unsw", SETTINGS, "cpu", "CPU")
    return calls


def _tables(out: Path) -> dict:
    return {name: (out / f"{name}.csv").read_text() for name in tabpfn_script.OUTPUTS.values()}


def test_tabpfn_chay_tiep_sau_khi_bi_ngat(monkeypatch, tmp_path):
    full = _run_fake(monkeypatch, tmp_path / "lien_mach")
    n_main = len(tabpfn_script.plan(SETTINGS["sizes"], SETTINGS["repeats"], SETTINGS["tabpfn_repeats"])) + 1
    assert len(full) == n_main + 1 and full[-1] == ("tabpfn", 300, 4)        # + bước kiểm tra, ở cỡ lớn nhất
    expected = _tables(tmp_path / "lien_mach")

    out = tmp_path / "bi_ngat"
    assert len(_run_fake(monkeypatch, out, fail_at=6)) == 6                  # 5 lần train đã ghi rồi bị ngắt
    resumed = _run_fake(monkeypatch, out)
    assert resumed == full[5:]                                                # chỉ train phần còn lại
    assert _tables(out) == expected                                           # bảng giống hệt lượt không bị ngắt

    assert _run_fake(monkeypatch, out) == full                                # lượt trước đã xong: chạy lại từ đầu
    assert _tables(out) == expected

    out = tmp_path / "ngat_o_buoc_kiem_tra"
    _run_fake(monkeypatch, out, fail_at=n_main + 1)
    assert _run_fake(monkeypatch, out) == full[-1:]                           # chỉ còn bước kiểm tra
    assert _tables(out) == expected


def _benign_attacks(seed=0):
    df = make_flows(1200, seed=seed, n_duplicates=0)
    attack = df[config.LABEL_BIN] == 1
    df.loc[attack, "IN_PKTS"] += 300
    df.loc[attack, "MIN_TTL"] = 254
    return df[~attack], df[attack], preprocessing.feature_columns(df)


def test_autoencoder_mau_tan_cong_va_dau_van_tay_benign(monkeypatch):
    benign, attacks, _ = _benign_attacks()
    monkeypatch.setattr(ae_script, "SELECT_ATTACK_ROWS", 20)
    sample = ae_script.attack_sample(pd.concat([benign, attacks]))
    assert (sample[config.LABEL_BIN] == 1).all()
    assert sample[config.LABEL_FAMILY].value_counts().max() == 20
    assert ae_script.benign_key(benign) == ae_script.benign_key(benign.sample(frac=1, random_state=0))
    assert ae_script.benign_key(benign) != ae_script.benign_key(benign.iloc[1:])


def test_autoencoder_chon_ung_vien_bang_train(monkeypatch):
    pytest.importorskip("torch")
    benign, attacks, cols = _benign_attacks()
    profile = {"grid": ({"hidden_dims": (16,), "latent_dim": 4}, {"hidden_dims": (32,), "latent_dim": 8}),
               "scores": ("mse", "scaled"), "train": {"batch_size": 64, "patience": 0}}
    trained = ae_script.train_autoencoders(benign, cols, profile, "cpu", epochs=3, alpha=0.05)
    assert trained["n_holdout"] == round(len(benign) * ae_script.SELECT_HOLDOUT)
    assert trained["n_fit"] + trained["n_holdout"] == len(benign)
    monkeypatch.setattr(ae_script, "SELECT_MIN_ROWS", 40)
    model, score, rows = ae_script.choose_candidate(trained, attacks, cols, alpha=0.05)
    assert len(rows) == 4 and sum(r["selected"] for r in rows) == 1
    best = max(rows, key=lambda r: r["macro_dr"])
    chosen = next(r for r in rows if r["selected"])
    assert chosen["macro_dr"] == best["macro_dr"]
    assert chosen["config"] == ae_script.candidate_name(model["config"], score)
    assert model["pipe"][-1].score == score
    counts = attacks[config.LABEL_FAMILY].value_counts()
    assert chosen["families_counted"].split(",") == sorted(counts[counts >= 40].index)   # họ quá ít dòng: không tính
    dr = json.loads(chosen["dr_by_family"])
    assert set(dr) == set(counts.index)
    assert chosen["macro_dr"] == pytest.approx(np.mean([dr[f] for f in chosen["families_counted"].split(",")]))
    assert all(abs(r["holdout_fpr"] - 0.05) < 0.03 for r in rows)          # ngưỡng: FPR α trên Benign giữ lại

    one = {"grid": profile["grid"][:1], "scores": ("mse",), "train": profile["train"]}
    single = ae_script.train_autoencoders(benign, cols, one, "cpu", epochs=2, alpha=0.05)
    assert single["n_holdout"] == 0 and single["n_fit"] == len(benign)       # một ứng viên: không giữ lại Benign
    _, score, rows = ae_script.choose_candidate(single, attacks, cols, alpha=0.05)
    assert score == "mse" and len(rows) == 1 and rows[0]["selected"] and "macro_dr" not in rows[0]
