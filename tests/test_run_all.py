"""Kiểm tra scripts/run_all.py (C6): đủ bước, đúng thứ tự phụ thuộc, lệnh hợp lệ; kernel của notebook chạy được cả
khi máy có cấu hình IPython kiểu Colab."""
import importlib.util
import json
import subprocess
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


def test_bo_buoc_c8():
    from src import cross
    steps = run_all.STEP_SETS["c8"]()
    names = [s.name for s in steps]
    assert run_all.STEP_SETS["all"]() == STEPS and len(names) == len(set(names))
    assert names[0] == "test" and names[-1] == "c8-report"
    data_steps = [n for n in names if n.startswith("data-")]
    split_steps = [n for n in names if n.startswith("c8-splits-")]
    assert len(data_steps) == len(split_steps) == len(cross.NETWORKS)
    # mỗi chiều cần cả ba mạng: mọi bước dữ liệu và file chia xong trước bước tính toán đầu tiên
    assert max(map(names.index, data_steps)) < min(map(names.index, split_steps))
    assert max(map(names.index, split_steps)) < names.index("c8-transfer") < names.index("c8-report")
    assert {s.args[-1] for s in steps if s.name.startswith("c8-ablation-")} == set(cross.SOURCES)
    assert {s.args[-1] for s in steps if s.name.startswith("c8-models-")} == set(cross.NETWORKS)
    assert not any("c8-" in n for n in NAMES)                   # make all không chạy phần này


def test_lenh_cua_notebook():
    nb = next(s for s in STEPS if s.name == "nb-B01")
    inplace = run_all.command(nb)
    assert "--inplace" in inplace and inplace[-1] == "notebooks/B01_eda_cic2018.ipynb"
    out = run_all.command(nb, notebooks_out=Path("/tmp/ra"))
    assert f"--ExecutePreprocessor.kernel_name={run_all.KERNEL_NAME}" in out and "--inplace" not in out
    assert out[out.index("--output") + 1] == "B01_eda_cic2018"          # không thêm đuôi .nbconvert


# Cấu hình IPython có sẵn trên máy Colab (lỗi bước nb-A01 lúc chạy C6 trên Colab)
COLAB_CONFIG = "c.IPKernelApp.kernel_class = 'google.colab._kernel.Kernel'\n"


def test_kernel_rieng_bo_qua_file_cau_hinh(tmp_path):
    from ipykernel.kernelapp import IPKernelApp
    spec = importlib.util.spec_from_file_location("run_all_kernel", ROOT / "scripts" / "run_all_kernel.py")
    run_all_kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_all_kernel)
    (tmp_path / "ipython_config.py").write_text(COLAB_CONFIG, encoding="utf-8")

    thuong = IPKernelApp()
    thuong.config_file_paths = [str(tmp_path)]
    with pytest.raises(SystemExit):     # "Bad config encountered during initialization" rồi thoát, như trên Colab
        thuong.load_config_file()
    rieng = run_all_kernel.NoConfigKernelApp()
    rieng.config_file_paths = [str(tmp_path)]
    rieng.load_config_file()
    assert rieng.kernel_class.__name__ == "IPythonKernel"


def test_notebook_chay_duoc_khi_may_co_cau_hinh_ipython_kieu_colab(tmp_path, monkeypatch):
    import nbformat
    profile = tmp_path / "ipython_cua_may" / "profile_default"
    profile.mkdir(parents=True)
    (profile / "ipython_config.py").write_text(COLAB_CONFIG, encoding="utf-8")
    monkeypatch.setenv("IPYTHONDIR", str(profile.parent))     # kernel thường đọc file này rồi chết ngay khi khởi động
    monkeypatch.setattr(run_all, "RUN_DIR", tmp_path / "run_all")
    run_all.RUN_DIR.mkdir()
    nb_path = tmp_path / "nho.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
        "import os, sys\nprint(sys.prefix)\nprint(os.environ['IPYTHONDIR'])")]), nb_path)

    step = run_all.Step("nb-nho", (str(nb_path),), kind="notebook")
    env = run_all.make_kernel(tmp_path / "kernel")
    code, _, _ = run_all.run_step(step, run_all.command(step, notebooks_out=tmp_path / "out"), env)
    assert code == 0, run_all.log_path(step).read_text(encoding="utf-8")
    cell = nbformat.read(tmp_path / "out" / "nho.ipynb", as_version=4).cells[0]
    lines = "".join(o.get("text", "") for o in cell.outputs).splitlines()
    assert lines == [sys.prefix, str(tmp_path / "kernel" / "ipython")]   # cùng môi trường Python, thư mục IPython riêng


def test_chon_buoc():
    assert [s.name for s in run_all.select(STEPS, only=["classify-cic2018-*"])] == \
        [f"classify-cic2018-{sc}" for sc in run_all.SCENARIO_GROUPS]
    part = run_all.select(STEPS, start="report", until="nb-A01", skip=["nb-*"])
    assert [s.name for s in part] == ["report"]
    with pytest.raises(SystemExit):
        run_all.select(STEPS, only=["khong-co-buoc-nay"])
    with pytest.raises(SystemExit):
        run_all.select(STEPS, start="khong-co-buoc-nay")


def test_notebook_sua_code_sau_lan_chay_thi_chay_lai(tmp_path, monkeypatch):
    import nbformat

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path,
                              check=True, capture_output=True, text=True).stdout.strip()

    nb_path = tmp_path / "notebooks" / "nho.ipynb"
    nb_path.parent.mkdir()
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell("# chữ"), nbformat.v4.new_code_cell("x = 1")])
    nbformat.write(nb, nb_path)
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "notebook")
    monkeypatch.setattr(run_all, "ROOT", tmp_path)
    monkeypatch.setattr(run_all, "RUN_DIR", tmp_path / "run_all")
    run_all.RUN_DIR.mkdir()
    step = run_all.Step("nb-nho", ("notebooks/nho.ipynb",), kind="notebook")
    assert not run_all.is_done(step)                                          # chưa chạy
    run_all.done_path(step).write_text(json.dumps({"commit": git("rev-parse", "--short", "HEAD")}))
    assert run_all.is_done(step)

    nb.cells[0].source = "# chữ đã sửa"
    nb.cells[1].outputs = [nbformat.v4.new_output("stream", name="stdout", text="1")]
    nbformat.write(nb, nb_path)
    assert run_all.is_done(step)                                              # sửa ô chữ, có output: không chạy lại
    nb.cells[1].source = "x = 2"
    nbformat.write(nb, nb_path)
    assert not run_all.is_done(step)                                          # sửa code: chạy lại
    run_all.done_path(step).write_text(json.dumps({"commit": "khongcocommitnay"}))
    assert run_all.is_done(step)                                              # không tra được commit: coi như chưa sửa


def test_rerun_theo_nhan_moi_nhan_chay_lai_mot_lan(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_all, "RUN_DIR", tmp_path)
    step = next(s for s in STEPS if s.name == "autoencoder")
    info = {"step": step.name, "seconds": 5, "max_rss_gib": 1.0, "end": "2026-12-22 10:00:00"}
    assert not run_all.is_done(step) and not run_all.is_done(step, "gpu-1")
    run_all.done_path(step).write_text(json.dumps(info))                      # lượt chạy cũ, không nhãn
    assert run_all.is_done(step) and not run_all.is_done(step, "gpu-1")
    run_all.done_path(step).write_text(json.dumps({**info, "tag": "gpu-1"}))   # xong trong lượt gpu-1
    assert run_all.is_done(step) and run_all.is_done(step, "gpu-1") and not run_all.is_done(step, "gpu-2")
    run_all.print_status([step], "gpu-2")
    out = capsys.readouterr().out
    assert "chờ chạy lại (lượt gpu-2)" in out and "0/1 bước đã xong" in out

    def main(*argv):
        monkeypatch.setattr(sys, "argv", ["run_all.py", *argv])
        run_all.main()
        return capsys.readouterr().out

    assert "04_run_autoencoder.py" not in main("--only", "autoencoder", "--rerun", "gpu-1", "--dry-run")
    assert "04_run_autoencoder.py" in main("--only", "autoencoder", "--rerun", "gpu-2", "--dry-run")
    listing = main("--only", "autoencoder", "tabpfn-*", "--rerun", "gpu-1", "--list")      # --list: chỉ bước được chọn
    assert "1/3 bước đã xong" in listing and "tabpfn-unsw" in listing and "classify" not in listing
