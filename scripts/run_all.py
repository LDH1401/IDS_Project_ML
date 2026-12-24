"""Chạy lại toàn bộ dự án: pytest, mọi bước của make all rồi mọi notebook, đúng thứ tự; bị ngắt thì chạy tiếp.  (C6)

Chạy: python scripts/run_all.py                          # mọi bước chưa xong
      python scripts/run_all.py --list                   # các bước: xong chưa, mất bao lâu, RAM đỉnh
      python scripts/run_all.py --only "classify-*"      # chỉ một số bước (tên, hoặc mẫu có dấu *)
      python scripts/run_all.py --only tune-unsw --force # chạy lại một bước dù đã xong
      python scripts/run_all.py --only autoencoder "tabpfn-*" --rerun gpu-1   # chạy lại một lần, bị ngắt thì làm tiếp
      python scripts/run_all.py --dry-run                # chỉ in lệnh, không chạy
      python scripts/run_all.py --set c8                 # chỉ phần S4 trên ba mạng (C8), không thuộc make all
Trên Google Colab: chạy qua notebook colab/run_all_colab.ipynb (README, mục chạy lại toàn bộ trên Google Colab);
phần C8 qua colab/s4_ba_mang_colab.ipynb.

- Mỗi bước là một lệnh con: pytest, một script, hoặc một notebook chạy bằng nbconvert. Log đầy đủ ghi nối vào
  results/run_all/<bước>.log; bước xong thì ghi results/run_all/<bước>.done (thời gian chạy, RAM đỉnh).
- Chạy lại lệnh này thì bỏ qua các bước đã có file .done, trừ notebook đã sửa code sau lần chạy đó (so với commit
  ghi trong file .done; chỉ sửa ô chữ thì không tính). Bị ngắt giữa chừng (Colab mất kết nối, hết phiên): chạy
  lại đúng lệnh cũ, bước đang dở chạy lại từ đầu. Chạy lại một bước bằng --force thì các bước sau dùng kết quả
  của nó không tự chạy lại: thêm --from <bước> --force nếu cần.
- --rerun NHÃN: chạy lại các bước được chọn dù đã xong, nhưng mỗi nhãn chỉ một lần: file .done ghi nhãn của lượt
  chạy, bước đã xong trong lượt cùng nhãn thì bỏ qua. Bị ngắt thì chạy lại đúng lệnh cũ để làm tiếp (--force thì
  lần nào cũng chạy lại mọi bước được chọn). Notebook Colab chạy lại TabPFN, Autoencoder trên GPU dùng cách này.
- Bước nào lỗi thì dừng ngay và in đường dẫn log; sửa xong chạy lại lệnh cũ.
- Mỗi lúc chỉ một lượt chạy (file results/run_all/LOCK), để hai lượt không cùng ghi một file.
- Thứ tự như make all, trừ hai chỗ. Bộ phát hiện bất thường (anomaly) chạy trước Autoencoder, vì
  04_run_autoencoder.py so hệ lai của nó với dự đoán hệ lai đã lưu ở bước anomaly. Các bước nặng tách theo bộ dữ
  liệu (và theo kịch bản ở bước phân loại) để bị ngắt thì mất ít việc.
- Notebook chạy sau mọi script, theo thứ tự phụ thuộc: B04 đọc bảng của A03 và B03, C01 tổng hợp mọi bảng.
  Kernel của notebook là kernel riêng run_all tạo lúc chạy (make_kernel): cùng trình Python này, không đọc cấu hình
  IPython của máy (trên Colab, cấu hình đó làm kernel thường chết ngay khi khởi động).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, cross  # noqa: E402

RUN_DIR = config.RESULTS_DIR / "run_all"
SCENARIO_GROUPS = ("S1", "S2", "S3", "S4")                      # S3 = mọi S3-<họ>
IMBALANCE = ("none", "class_weight", "undersample", "smote")    # như make imbalance (A7)
NOTEBOOKS = (
    "A01_eda_unsw", "B01_eda_cic2018", "A02_classifiers_s1_s2", "A03_shap_shortcut", "A04_adversarial",
    "A05_tabpfn", "B02_anomaly_hybrid", "B03_scenarios_s3_s4", "B04_shift_analysis", "B05_conformal",
    "B06_autoencoder", "C01_results_summary",
)
KERNEL_NAME = "ids-run-all"     # kernel của các bước notebook, tạo lúc chạy (make_kernel)


@dataclass(frozen=True)
class Step:
    name: str
    args: tuple[str, ...]       # script: đường dẫn và tham số; notebook: đường dẫn .ipynb; pytest: tham số
    kind: str = "script"        # script | pytest | notebook


def build_steps() -> list[Step]:
    """Mọi bước theo thứ tự chạy."""
    def per_dataset(name: str, script: str, *extra: str) -> list[Step]:
        return [Step(f"{name}-{ds}", (f"scripts/{script}", "--dataset", ds, *extra)) for ds in config.DATASETS]

    steps = [Step("test", ("-q", "-x"), kind="pytest")]
    steps += per_dataset("data", "01_prepare_data.py")
    steps += per_dataset("splits", "02_make_splits.py")
    steps += [Step(f"classify-{ds}-{sc}", ("scripts/03_run_classifiers.py", "--dataset", ds, "--scenarios", sc))
              for ds in config.DATASETS for sc in SCENARIO_GROUPS]
    steps += per_dataset("imbalance", "03_run_classifiers.py", "--scenarios", "S2", "--imbalance", *IMBALANCE)
    steps += per_dataset("tune", "03_tune_classifier.py")
    steps += per_dataset("anomaly", "04_run_anomaly_hybrid.py")
    # Autoencoder: cả hai bộ một lần, vì script ghi lại cả bảng b14_*
    steps.append(Step("autoencoder", ("scripts/04_run_autoencoder.py",)))
    steps += per_dataset("tabpfn", "03_run_tabpfn.py")
    steps += per_dataset("shap", "03_explain_shap.py")
    steps += per_dataset("ablation", "03_shortcut_ablation.py")
    steps.append(Step("cases", ("scripts/03_case_study.py",)))
    steps += per_dataset("attack", "05_run_adversarial.py")
    steps.append(Step("report", ("scripts/06_make_tables_figures.py",)))
    steps += [Step(f"nb-{nb.split('_')[0]}", (f"notebooks/{nb}.ipynb",), kind="notebook") for nb in NOTEBOOKS]
    return steps


def build_c8_steps() -> list[Step]:
    """S4 trên ba mạng (C8): từ CSV gốc của ba bộ tới bảng và hình c8_*. Tách theo mạng dùng để train, để bị ngắt thì
    mất ít việc. Không đụng tới kết quả của make all, trừ nhật ký chung experiments_A.csv (chỉ ghi thêm dòng C8)."""
    script = "scripts/07_cross_network.py"
    steps = [Step("test", ("-q", "-x"), kind="pytest")]
    steps += [Step(f"data-{ds}", ("scripts/01_prepare_data.py", "--dataset", ds)) for ds in cross.NETWORKS]
    steps += [Step(f"c8-splits-{ds}", ("scripts/02_make_splits.py", "--dataset", ds, "--only-s4"))
              for ds in cross.NETWORKS]
    steps += [Step("c8-transfer", (script, "transfer")), Step("c8-shift", (script, "shift"))]
    steps += [Step(f"c8-models-{ds}", (script, "models", "--source", ds)) for ds in cross.NETWORKS]
    steps += [Step(f"c8-ablation-{source.replace('+', '-')}", (script, "ablation", "--source", source))
              for source in cross.SOURCES]
    steps.append(Step("c8-report", (script, "report")))
    return steps


STEP_SETS = {"all": build_steps, "c8": build_c8_steps}


def command(step: Step, notebooks_out: Path | None = None) -> list[str]:
    """Lệnh của một bước, chạy bằng đúng trình Python đang chạy file này (Python của môi trường dự án)."""
    py = sys.executable
    if step.kind == "pytest":
        return [py, "-m", "pytest", *step.args]
    if step.kind == "notebook":
        nb = Path(step.args[0])
        where = ["--output-dir", str(notebooks_out), "--output", nb.stem] if notebooks_out else ["--inplace"]
        return [py, "-m", "nbconvert", "--to", "notebook", "--execute", *where,
                f"--ExecutePreprocessor.kernel_name={KERNEL_NAME}", "--ExecutePreprocessor.timeout=-1", str(nb)]
    return [py, *step.args]


def make_kernel(where: Path) -> dict[str, str]:
    """Tạo kernelspec KERNEL_NAME trong thư mục where; trả về biến môi trường để nbconvert tìm thấy nó.

    Kernel chạy bằng chính trình Python đang chạy file này, qua scripts/run_all_kernel.py: không đọc file cấu hình
    IPython nào, và có thư mục IPython riêng nên cũng không chạy file startup của máy. Trên Colab, cấu hình IPython có
    sẵn của máy đặt kernel_class = google.colab._kernel.Kernel, làm kernel thường của venv chết ngay khi khởi động.
    """
    spec_dir = where / "kernels" / KERNEL_NAME
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "argv": [sys.executable, str(ROOT / "scripts" / "run_all_kernel.py"), "-f", "{connection_file}"],
        "display_name": "Python (run_all)",
        "language": "python",
        "env": {"IPYTHONDIR": str(where / "ipython")},
    }
    (spec_dir / "kernel.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    old = os.environ.get("JUPYTER_PATH")      # thư mục đứng đầu JUPYTER_PATH được tìm kernelspec trước tiên
    return {"JUPYTER_PATH": os.pathsep.join([str(where), old]) if old else str(where)}


def select(steps: list[Step], only=None, skip=None, start=None, until=None) -> list[Step]:
    """Lọc bước theo --only, --skip (tên hoặc mẫu có dấu *), --from, --until (tên bước)."""
    names = [s.name for s in steps]
    for name in (start, until):
        if name is not None and name not in names:
            raise SystemExit(f"Không có bước {name!r}. Xem danh sách: python scripts/run_all.py --list")
    lo = names.index(start) if start else 0
    hi = names.index(until) + 1 if until else len(steps)
    chosen = steps[lo:hi]
    if only:
        unknown = [p for p in only if not any(fnmatch.fnmatchcase(n, p) for n in names)]
        if unknown:
            raise SystemExit(f"Không bước nào khớp {unknown}. Xem danh sách: python scripts/run_all.py --list")
        chosen = [s for s in chosen if any(fnmatch.fnmatchcase(s.name, p) for p in only)]
    if skip:
        chosen = [s for s in chosen if not any(fnmatch.fnmatchcase(s.name, p) for p in skip)]
    return chosen


# ------------------------------------------------------------------ trạng thái, khoá
def done_path(step: Step) -> Path:
    return RUN_DIR / f"{step.name}.done"


def log_path(step: Step) -> Path:
    return RUN_DIR / f"{step.name}.log"


def notebook_code(text: str) -> list[str]:
    """Mã của các ô code trong một notebook (nội dung file .ipynb), bỏ qua ô chữ và output."""
    return ["".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "code"]


def code_changed(step: Step) -> bool:
    """Bước notebook đã xong nhưng code của notebook đã sửa sau commit của lần chạy đó (ghi trong file .done)."""
    if step.kind != "notebook" or not done_path(step).exists():
        return False
    commit = json.loads(done_path(step).read_text(encoding="utf-8")).get("commit", "?")
    then = subprocess.run(["git", "show", f"{commit}:{step.args[0]}"], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8")
    if then.returncode != 0:            # không tra được commit đó (không phải repo git, commit lạ): coi như chưa sửa
        return False
    return notebook_code(then.stdout) != notebook_code((ROOT / step.args[0]).read_text(encoding="utf-8"))


def is_done(step: Step, tag: str | None = None) -> bool:
    """Có file .done và (bước notebook) code chưa sửa sau lần chạy đó; với tag (--rerun) thì file .done còn phải là
    của lượt chạy mang nhãn đó."""
    if not done_path(step).exists() or code_changed(step):
        return False
    return tag is None or _done_info(step).get("tag") == tag


def _done_info(step: Step) -> dict:
    try:
        return json.loads(done_path(step).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} giây"
    m = round(seconds / 60)
    return f"{m // 60} giờ {m % 60:02d} phút" if m >= 60 else f"{m} phút"


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _pid_alive(pid) -> bool:
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:           # không có psutil, pid lạ: coi như đã dừng
        return False


def acquire_lock() -> Path:
    """Ghi file khoá; dừng nếu một lượt khác trên cùng máy vẫn đang chạy."""
    lock = RUN_DIR / "LOCK"
    me = {"pid": os.getpid(), "host": socket.gethostname(), "boot_id": _boot_id(), "start": _now()}
    if lock.exists():
        try:
            other = json.loads(lock.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            other = {}
        same_machine = other.get("host") == me["host"] and other.get("boot_id") == me["boot_id"]
        if same_machine and _pid_alive(other.get("pid")):
            raise SystemExit(f"Đang có một lượt chạy khác (PID {other['pid']}, từ {other.get('start')}). "
                             "Chờ lượt đó xong, hoặc dừng nó rồi chạy lại.")
        if other and not same_machine:
            print(f"Bỏ qua khoá cũ của máy {other.get('host')} (từ {other.get('start')}): coi như lượt đó đã dừng.")
    lock.write_text(json.dumps(me), encoding="utf-8")
    return lock


def release_lock(lock: Path) -> None:
    try:
        if json.loads(lock.read_text(encoding="utf-8")).get("pid") == os.getpid():
            lock.unlink()
    except (OSError, ValueError):
        pass


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() or "?"
    except OSError:
        return "?"


# ------------------------------------------------------------------ chạy
class PeakMemory:
    """RAM đỉnh (RSS) của tiến trình con cộng mọi tiến trình cháu (ví dụ kernel của notebook), đo mỗi 2 giây."""

    def __init__(self, pid: int):
        self.peak = 0
        self._stop = threading.Event()
        try:
            import psutil
            self._proc = psutil.Process(pid)
        except Exception:
            self._proc = None
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while self._proc is not None and not self._stop.wait(2):
            try:
                procs = [self._proc, *self._proc.children(recursive=True)]
            except Exception:
                continue
            rss = 0
            for p in procs:
                try:
                    rss += p.memory_info().rss
                except Exception:
                    pass
            self.peak = max(self.peak, rss)

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=5)
        return self.peak / 2**30


def run_step(step: Step, cmd: list[str], notebook_env: dict[str, str] | None = None) -> tuple[int, float, float]:
    """Chạy một bước, in ra màn hình và ghi nối vào log. Trả về (mã thoát, số giây, RAM đỉnh GiB).

    notebook_env: biến môi trường thêm cho bước notebook (của make_kernel)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if step.kind == "notebook":
        env.pop("MPLBACKEND", None)     # kernel dùng backend inline: hình hiện trong notebook đã chạy
        env.update(notebook_env or {})
    else:
        env["MPLBACKEND"] = "Agg"
    start = time.time()
    with open(log_path(step), "a", encoding="utf-8") as log:
        log.write(f"\n===== {_now()} · commit {_git_commit()} · {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        mem = PeakMemory(proc.pid)
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait()
            log.write(f"===== {_now()}: bị dừng bằng tay\n")
            raise
        finally:
            peak = mem.stop()
        seconds = time.time() - start
        log.write(f"===== {_now()}: mã thoát {code}, {_duration(seconds)}, RAM đỉnh {peak:.1f} GiB\n")
    return code, seconds, peak


def print_status(steps: list[Step], tag: str | None = None) -> None:
    total, n_done = 0.0, 0
    width = max(len(s.name) for s in steps)
    for s in steps:
        if is_done(s, tag):
            info = _done_info(s)
            total += info["seconds"]
            n_done += 1
            print(f"  xong  {s.name:<{width}}  {_duration(info['seconds']):>14}  "
                  f"RAM đỉnh {info['max_rss_gib']:5.1f} GiB  ({info['end']})")
        else:
            state = ("chạy lại: code notebook đã sửa" if code_changed(s) else
                     f"chờ chạy lại (lượt {tag})" if done_path(s).exists() else
                     "đang dở" if log_path(s).exists() else "chưa chạy")
            print(f"  ·     {s.name:<{width}}  {state}")
    print(f"{n_done}/{len(steps)} bước đã xong, tổng thời gian chạy {_duration(total)}. "
          f"Trạng thái lưu ở {RUN_DIR}")


def _machine_info() -> str:
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.0f} GiB RAM"
    except Exception:
        ram = "RAM không rõ"
    return f"{os.cpu_count()} nhân ảo, {ram}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=list(STEP_SETS), default="all",
                        help="bộ bước: all (mặc định) là toàn bộ dự án; c8 là S4 trên ba mạng (cần thêm CSV ToN-IoT)")
    parser.add_argument("--list", action="store_true", help="in danh sách bước và trạng thái rồi thoát")
    parser.add_argument("--only", nargs="+", metavar="BƯỚC", help="chỉ chạy các bước này (tên hoặc mẫu có dấu *)")
    parser.add_argument("--skip", nargs="+", metavar="BƯỚC", help="bỏ qua các bước này (tên hoặc mẫu có dấu *)")
    parser.add_argument("--from", dest="start", metavar="BƯỚC", help="bắt đầu từ bước này")
    parser.add_argument("--until", metavar="BƯỚC", help="dừng sau bước này")
    parser.add_argument("--force", action="store_true", help="chạy lại cả các bước đã xong (trong các bước được chọn)")
    parser.add_argument("--rerun", metavar="NHÃN",
                        help="chạy lại các bước được chọn một lần cho mỗi nhãn: bước đã xong trong lượt cùng nhãn "
                             "thì bỏ qua")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in lệnh của các bước sẽ chạy")
    # Bản đầu của notebook Colab truyền --kernel ids. Nay notebook luôn chạy bằng kernel riêng (make_kernel) nên
    # tham số này không còn tác dụng; vẫn nhận để lệnh cũ không lỗi.
    parser.add_argument("--kernel", help=argparse.SUPPRESS)
    parser.add_argument("--notebooks-out", type=Path, metavar="THƯ_MỤC",
                        help="lưu notebook đã chạy vào thư mục này thay vì ghi đè notebooks/ "
                             "(Colab: thư mục trên Drive)")
    args = parser.parse_args()

    steps = STEP_SETS[args.set]()
    chosen = select(steps, args.only, args.skip, args.start, args.until)
    if args.list:
        print_status(chosen, args.rerun)
        return
    todo = [s for s in chosen if args.force or not is_done(s, args.rerun)]
    if args.dry_run:
        for s in todo:
            print(f"{s.name}: {' '.join(command(s, args.notebooks_out))}")
        return
    if not todo:
        print(f"Các bước được chọn đều đã xong ({len(chosen)} bước). Xem: python scripts/run_all.py --list")
        return

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if args.notebooks_out:
        args.notebooks_out.mkdir(parents=True, exist_ok=True)
    kernel_dir = tempfile.TemporaryDirectory(prefix="ids_run_all_")    # kernelspec của bước notebook, xoá khi xong
    notebook_env = make_kernel(Path(kernel_dir.name))
    lock = acquire_lock()
    t0 = time.time()
    try:
        print(f"{_now()} · commit {_git_commit()} · {_machine_info()} · Python {sys.version.split()[0]}")
        print(f"Dữ liệu: {config.DATA_DIR} · kết quả: {config.RESULTS_DIR}")
        print(f"Cần chạy {len(todo)} bước (đã xong {len(chosen) - len(todo)} trong {len(chosen)} bước được chọn).",
              flush=True)
        for i, step in enumerate(todo, 1):
            cmd = command(step, args.notebooks_out)
            done_path(step).unlink(missing_ok=True)
            print(f"\n{'=' * 100}\n[{i}/{len(todo)}] {step.name} · {_now()} · {' '.join(cmd)}\n{'=' * 100}", flush=True)
            code, seconds, peak = run_step(step, cmd, notebook_env)
            if code != 0:
                raise SystemExit(f"\nBước {step.name} lỗi (mã thoát {code}) sau {_duration(seconds)}. "
                                 f"Log: {log_path(step)}\nSửa lỗi rồi chạy lại đúng lệnh cũ: "
                                 "các bước đã xong sẽ được bỏ qua.")
            done_path(step).write_text(json.dumps({
                "step": step.name, "command": cmd, "commit": _git_commit(), "end": _now(),
                "seconds": round(seconds, 1), "max_rss_gib": round(peak, 2),
                **({"tag": args.rerun} if args.rerun else {}),
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"--> {step.name} xong sau {_duration(seconds)}, RAM đỉnh {peak:.1f} GiB "
                  f"(tổng lượt này: {_duration(time.time() - t0)})", flush=True)
        print(f"\nXong {len(todo)} bước sau {_duration(time.time() - t0)}.")
        print_status(chosen, args.rerun)
    except KeyboardInterrupt:
        raise SystemExit("\nĐã dừng. Chạy lại đúng lệnh cũ để làm tiếp.")
    finally:
        kernel_dir.cleanup()
        release_lock(lock)


if __name__ == "__main__":
    main()
