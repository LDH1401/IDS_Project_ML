"""Kiểm tra danh sách bước của scripts/run_all.py (C6): đủ bước, đúng thứ tự phụ thuộc, lệnh hợp lệ."""
import importlib.util
import sys
from pathlib import Path

import pytest

from src import config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_all", ROOT / "scripts" / "run_all.py")
run_all = importlib.util.module_from_spec(_spec)
sys.modules["run_all"] = run_all          # dataclass cần tìm thấy module của nó trong sys.modules
_spec.loader.exec_module(run_all)

STEPS = run_all.build_steps()
NAMES = [s.name for s in STEPS]


def test_ten_buoc_khong_trung_va_file_ton_tai():
    assert len(NAMES) == len(set(NAMES))
    for s in STEPS:
        if s.kind in ("script", "notebook"):
            assert (ROOT / s.args[0]).exists(), s
    # mọi notebook phân tích đều được chạy lại
    assert {f"notebooks/{p.name}" for p in (ROOT / "notebooks").glob("*.ipynb")} == \
        {s.args[0] for s in STEPS if s.kind == "notebook"}


def test_thu_tu_phu_thuoc():
    pos = NAMES.index
    assert NAMES[0] == "test"
    for ds in config.DATASETS:
        assert pos(f"data-{ds}") < pos(f"splits-{ds}") < pos(f"classify-{ds}-S1")
        assert pos(f"classify-{ds}-S4") < pos(f"anomaly-{ds}") < pos("autoencoder")
        assert pos(f"anomaly-{ds}") < pos(f"attack-{ds}")
    # S4 của mỗi bộ test trên bộ kia: mọi file chia phải có trước bước phân loại đầu tiên
    assert max(pos(f"splits-{ds}") for ds in config.DATASETS) < min(n for n, s in enumerate(STEPS)
                                                                   if s.name.startswith("classify-"))
    first_nb = min(n for n, s in enumerate(STEPS) if s.kind == "notebook")
    assert all(s.kind == "notebook" for s in STEPS[first_nb:]) and pos("report") < first_nb
    assert pos("nb-A03") < pos("nb-B04") and pos("nb-B03") < pos("nb-B04")
    assert NAMES[-1] == "nb-C01"


def test_lenh_cua_notebook():
    nb = next(s for s in STEPS if s.name == "nb-B01")
    inplace = run_all.command(nb)
    assert "--inplace" in inplace and inplace[-1] == "notebooks/B01_eda_cic2018.ipynb"
    out = run_all.command(nb, kernel="ids", notebooks_out=Path("/tmp/ra"))
    assert "--ExecutePreprocessor.kernel_name=ids" in out and "--inplace" not in out
    assert out[out.index("--output") + 1] == "B01_eda_cic2018"          # không thêm đuôi .nbconvert


def test_chon_buoc():
    assert [s.name for s in run_all.select(STEPS, only=["classify-cic2018-*"])] == \
        [f"classify-cic2018-{sc}" for sc in run_all.SCENARIO_GROUPS]
    part = run_all.select(STEPS, start="report", until="nb-A01", skip=["nb-*"])
    assert [s.name for s in part] == ["report"]
    with pytest.raises(SystemExit):
        run_all.select(STEPS, only=["khong-co-buoc-nay"])
    with pytest.raises(SystemExit):
        run_all.select(STEPS, start="khong-co-buoc-nay")
