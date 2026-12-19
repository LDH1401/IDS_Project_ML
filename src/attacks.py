"""Tấn công đối kháng có ràng buộc và phòng vệ.  Phụ trách: A (A12, A13); B dùng cho mức 2 (B12)

Threat model (kế hoạch mục 4.4; mô tả đầy đủ ở notebook A04 mục 1): kẻ tấn công hộp đen, gửi flow và đọc được
quyết định cùng attack_score của bộ phân loại (model_oracle), không biết tham số mô hình hay dữ liệu train. Chỉ sửa
traffic của chính mình và phải giữ nguyên chức năng của cuộc tấn công. Hai mức (THREATS, load_constraints):
    "volume"  chỉ TĂNG các cột trong features.yaml → attacker_controllable (chèn độ trễ, đệm byte, chia nhỏ gói),
              mỗi cột tối đa (1 + ε) lần giá trị gốc; không sửa cột nào khác; cột derived tính lại (project).
    "stack"   như "volume", thêm các cột do ngăn xếp mạng của chính máy tấn công quyết định (attacker_settable):
              TTL ban đầu và cửa sổ TCP, đặt thành một giá trị mặc định phổ biến. ε không giới hạn các cột này.

Ba mức đánh giá:
    mức 1 (A12)  tấn công bộ phân loại, đo Recall theo ε: random_attack, greedy_attack. check_derived đối chiếu
                 định nghĩa cột dẫn xuất mà project dùng với dữ liệu
    mức 2 (B12)  cho các flow đã né bộ phân loại đi qua bộ phát hiện bất thường
    mức 3 (C3)   tấn công thích ứng nhắm cả hệ lai (tuỳ chọn): viết oracle cho hệ lai rồi dùng lại greedy_attack
Phòng vệ (A13): adversarial_training, noise_augmentation (đối chứng cùng số mẫu), feature squeezing
(squeeze, make_squeezed).

Luôn nhiễu trên giá trị THÔ (trước log1p, chuẩn hoá) rồi cho đi qua toàn bộ Pipeline.

Cách dùng:
    cons = load_constraints("stack")
    oracle = model_oracle(model)                     # model: Pipeline đã fit (classifiers.make_classifier)
    x_adv, evaded, queries = greedy_attack(oracle, x0, eps=0.2, constraints=cons)
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from src import config

THREATS = ("volume", "stack")

FLOW_DURATION, DURATION_IN, DURATION_OUT = "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT"
# FLOW_DURATION_MILLISECONDS trong dữ liệu không phải thời lượng thật: bằng 0 khi DURATION_IN = DURATION_OUT = 0,
# còn lại là ⌊(2³² − thời lượng µs) / 1000⌋ (thời lượng mang dấu âm bị tràn số), tức OVERFLOW_MS − max(DURATION_IN,
# DURATION_OUT) hoặc nhỏ hơn 1 do làm tròn (check_derived, notebook A04 mục 1)
OVERFLOW_MS = 4_294_967       # ⌊2³² / 1000⌋
IN_BYTES, IN_PKTS, MIN_PKT_LEN = "IN_BYTES", "IN_PKTS", "MIN_IP_PKT_LEN"
THROUGHPUT, SECOND_BYTES = "SRC_TO_DST_AVG_THROUGHPUT", "SRC_TO_DST_SECOND_BYTES"
MIN_TTL, MAX_TTL, WINDOW, PROTOCOL = "MIN_TTL", "MAX_TTL", "TCP_WIN_MAX_IN", "PROTOCOL"
TCP = 6
MIN_PACKET_BYTES = 40          # gói IPv4 + TCP nhỏ nhất (20 + 20 byte): kích thước gói thêm khi MIN_IP_PKT_LEN = 0
# Cột đếm gói theo kích thước IP ("# packets whose IP size <= 128", ...): mốc trên của từng cột
SIZE_EDGES = (128, 256, 512, 1024)
SIZE_COLUMNS = ("NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
                "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES")
SETTABLE_COLUMNS = {"initial_ttl": (MIN_TTL, MAX_TTL), "tcp_window": (WINDOW,)}
TTL_MAX = 255
WINDOW_MAX = 65535             # trường cửa sổ TCP 16 bit


def load_constraints(threat: str = "volume") -> dict:
    """Ràng buộc của threat model từ configs/features.yaml.  (A12)

    Khoá: attacker_controllable, derived, protected và attacker_settable ({nhóm: các giá trị mặc định}, rỗng
    với threat "volume"). Xem THREATS và docstring của module.
    """
    if threat not in THREATS:
        raise ValueError(f"threat phải là một trong {THREATS}, nhận {threat!r}")
    cfg = config.load_yaml("features")
    constraints = {key: cfg[key] for key in ("attacker_controllable", "derived", "protected")}
    constraints["attacker_settable"] = dict(cfg["attacker_settable"]) if threat == "stack" else {}
    unknown = set(constraints["attacker_settable"]) - set(SETTABLE_COLUMNS)
    if unknown:
        raise ValueError(f"attacker_settable có nhóm chưa hỗ trợ: {sorted(unknown)}")
    return constraints


def settable_columns(constraints: dict) -> list[str]:
    """Các cột kẻ tấn công đặt được theo constraints (rỗng với threat "volume")."""
    return [col for group in constraints.get("attacker_settable", {}) for col in SETTABLE_COLUMNS[group]]


def project(x_adv: pd.DataFrame, x0: pd.DataFrame, eps: float, constraints: dict | None = None) -> pd.DataFrame:
    """Đưa các flow đã sửa về miền hợp lệ của threat model.  (A12)

    x_adv, x0: cùng index, cùng cột (giá trị thô). Mọi cột không được nêu dưới đây giữ giá trị của x0, kể cả
    cột protected.
    - Cột "increase":     x0 ≤ x ≤ x0 · (1 + eps). Cột bằng 0 không tăng được: không cho cộng thêm lượng tuyệt
      đối, để ε luôn là tỉ lệ so với chính flow đó (threat model, A04 mục 1).
    - Cột "increase_int": như trên rồi làm tròn xuống số nguyên (không nhỏ hơn x0).
    - Ràng buộc giữa các cột (khi có đủ cột): IN_PKTS tăng thêm k gói thì IN_BYTES tăng ít nhất k · s, s là gói
      nhỏ nhất của flow (MIN_IP_PKT_LEN, hoặc MIN_PACKET_BYTES nếu cột này bằng 0); k bị giới hạn để IN_BYTES vẫn
      trong (1 + eps) lần. k gói này được cộng vào cột NUM_PKTS_* chứa kích thước s.
    - Cột derived, tính lại sau cùng (configs/features.yaml):
        SRC_TO_DST_AVG_THROUGHPUT, SRC_TO_DST_SECOND_BYTES: dòng đúng công thức nProbe tính lại đúng công thức;
        dòng lệch giữ hệ số lệch riêng, làm tròn để vẫn là giá trị hợp lệ.
        FLOW_DURATION_MILLISECONDS (giá trị tràn số, xem OVERFLOW_MS): độ trễ chèn vào chiều gửi làm flow dài
        thêm bao nhiêu (phần max(DURATION_IN, DURATION_OUT) tăng thêm) thì cột này giảm bấy nhiêu; bằng 0 thì
        giữ nguyên.
    - Cột attacker_settable (chỉ khi constraints có): MIN_TTL lấy từ x_adv, MAX_TTL dịch cùng một lượng, trong
      [1, 255]; dòng có MIN_TTL gốc bằng 0 giữ nguyên. TCP_WIN_MAX_IN lấy từ x_adv, trong [0, 65535], chỉ ở flow
      TCP có cửa sổ gốc > 0. project không bắt giá trị phải nằm trong danh sách mặc định: các hàm tấn công chọn.
    """
    _check_eps(eps)
    constraints = constraints or load_constraints()
    if not x_adv.index.equals(x0.index) or list(x_adv.columns) != list(x0.columns):
        raise ValueError("x_adv và x0 phải cùng index và cùng cột")
    out = x0.astype(float)
    base = {col: x0[col].to_numpy(dtype=float) for col in x0.columns}
    for col, rule in constraints["attacker_controllable"].items():
        if col not in out:
            continue
        value = np.clip(x_adv[col].to_numpy(dtype=float), base[col], base[col] * (1 + eps))
        if rule == "increase_int":
            value = np.maximum(_floor(value), base[col])
        elif rule != "increase":
            raise ValueError(f"{col}: quy tắc {rule!r} chưa hỗ trợ (chỉ increase, increase_int)")
        out[col] = value
    _link_packets(out, base, eps)
    _set_stack(out, x_adv, base, constraints.get("attacker_settable") or {})
    for col in constraints["derived"]:
        if col in out:
            out[col] = _recompute(col, out, base)
    return out


def random_perturbation(x0: pd.DataFrame, eps: float, constraints: dict | None = None, rng=None) -> pd.DataFrame:
    """Một điểm ngẫu nhiên trong miền ràng buộc cho mỗi flow, không hỏi mô hình.  (A12, A13)

    Mỗi cột attacker_controllable nhân với hệ số đều trong [1, 1 + eps]; với mỗi nhóm attacker_settable, mỗi
    flow chọn đều một trong: giữ nguyên hoặc một giá trị mặc định. Rồi project. rng: Generator hoặc seed
    (mặc định config.RANDOM_STATE).
    """
    constraints = constraints or load_constraints()
    rng = np.random.default_rng(config.RANDOM_STATE if rng is None else rng)
    x = x0.astype(float)
    for col in constraints["attacker_controllable"]:
        if col in x:
            x[col] = x[col].to_numpy() * rng.uniform(1.0, 1.0 + eps, len(x))
    for group, values in (constraints.get("attacker_settable") or {}).items():
        options = _settable_options(group, x0, values)
        if options is None:
            continue
        choice = rng.integers(0, len(options) + 1, len(x))      # len(options): giữ nguyên
        column = SETTABLE_COLUMNS[group][0]
        for k, option in enumerate(options):
            x.loc[choice == k, column] = option[choice == k]
    return project(x, x0, eps, constraints)


def model_oracle(model, columns: list[str] | None = None) -> Callable:
    """Hàm X → (detected, score) để tấn công model (Pipeline đã fit) theo kiểu hộp đen.  (A12)

    X: giá trị thô; columns: các cột mô hình nhận (mặc định mọi cột của X). detected: dự đoán khác Benign (lớp có
    xác suất cao nhất, như classifiers.predict_with_score); score: attack_score, càng cao càng nghi ngờ.
    """
    from src.models import classifiers

    benign = classifiers.benign_label(model.classes_)

    def oracle(X: pd.DataFrame):
        labels, score = classifiers.predict_with_score(model, X if columns is None else X[columns])
        return labels != benign, score

    return oracle


def random_attack(oracle: Callable, x0: pd.DataFrame, eps: float, constraints: dict | None = None,
                  n_tries: int = 50, seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Baseline: thử tối đa n_tries điểm ngẫu nhiên (random_perturbation) cho mỗi flow.  (A12)

    oracle: hàm X → (detected, score), ví dụ model_oracle(model). Dừng ở flow nào đã né (detected = False).
    Trả về (x_adv, evaded, queries): x_adv là điểm đã né, hoặc điểm có score thấp nhất nếu không né được; queries
    là số lần hỏi oracle cho mỗi flow, tính cả lần hỏi flow gốc (điểm trùng flow gốc không được hỏi lại).
    """
    constraints = constraints or load_constraints()
    _check_eps(eps)
    rng = np.random.default_rng(seed)
    x0 = x0.astype(float)
    best = x0.copy()
    detected, best_score = oracle(x0)
    best_score = np.asarray(best_score, dtype=float).copy()
    evaded, queries = ~np.asarray(detected), np.ones(len(x0), dtype=int)
    active = np.flatnonzero(~evaded)
    original = x0.to_numpy()
    for _ in range(n_tries):
        if not len(active):
            break
        cand = random_perturbation(x0.iloc[active], eps, constraints, rng)
        changed = (cand.to_numpy() != original[active]).any(axis=1)
        if not changed.any():
            continue                                # mọi flow rút trúng flow gốc (luôn vậy khi eps = 0, "volume")
        rows, cand = active[changed], cand[changed]
        det, score = oracle(cand)
        det, score = np.asarray(det), np.asarray(score, dtype=float)
        queries[rows] += 1
        better = ~det | (score < best_score[rows])
        best.iloc[rows[better]] = cand.to_numpy()[better]
        best_score[rows[better]] = score[better]
        evaded[rows[~det]] = True
        active = active[~evaded[active]]
    return best, evaded, queries


def greedy_attack(oracle: Callable, x0: pd.DataFrame, eps: float, constraints: dict | None = None,
                  step: float = 0.25, max_iter: int = 20) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Tấn công tham lam hộp đen: mỗi vòng thử mọi bước sửa hợp lệ, giữ bước làm attack_score giảm nhiều nhất.  (A12)

    Bước sửa của mỗi flow, so với điểm hiện tại (đều qua project):
    - đặt một cột attacker_controllable thành giá trị gốc · (1 + k · step · eps), k = 1..⌈1/step⌉: lưới đều trên
      miền ε của cột đó (step = 0,25: 25%, 50%, 75%, 100% giới hạn). Thử cả các mức xa thay vì chỉ cộng một bước
      nhỏ, vì điểm của mô hình cây là hằng số từng vùng: một bước nhỏ thường không làm điểm đổi;
    - đặt mọi cột attacker_controllable lên mức tối đa cùng lúc;
    - threat "stack": đặt TTL ban đầu thành từng giá trị mặc định, đặt TCP_WIN_MAX_IN thành từng giá trị mặc định.
    Bước nào làm flow né được (detected = False) thì chọn ngay (score thấp nhất trong các bước né được). Dừng ở flow
    đã né, khi không bước nào làm score giảm, hoặc sau max_iter vòng.
    Trả về (x_adv, evaded, queries) như random_attack; queries chỉ đếm các bước khác điểm hiện tại.
    """
    constraints = constraints or load_constraints()
    _check_eps(eps)
    if not 0 < step <= 1:
        raise ValueError(f"step phải trong (0, 1], nhận {step}")
    x0 = x0.astype(float)
    current = x0.copy()
    detected, score = oracle(x0)
    score = np.asarray(score, dtype=float).copy()
    evaded, queries = ~np.asarray(detected), np.ones(len(x0), dtype=int)
    active = np.flatnonzero(~evaded)
    for _ in range(max_iter):
        if not len(active):
            break
        now = current.iloc[active]
        now_values = now.to_numpy()
        parts, owners = [], []
        for cand in _greedy_moves(now, x0.iloc[active], eps, constraints, step):
            changed = (cand.to_numpy() != now_values).any(axis=1)
            if changed.any():
                parts.append(cand[changed])
                owners.append(np.flatnonzero(changed))
        if not parts:
            break
        candidates, owner = pd.concat(parts), np.concatenate(owners)
        det, cand_score = oracle(candidates)
        det, cand_score = np.asarray(det), np.asarray(cand_score, dtype=float)
        queries[active] += np.bincount(owner, minlength=len(active))
        order = np.lexsort((cand_score, det, owner))            # theo flow, bước né được trước, score tăng dần
        first = order[np.r_[True, owner[order][1:] != owner[order][:-1]]]
        who, best_det, best_score = owner[first], det[first], cand_score[first]
        take = ~best_det | (best_score < score[active[who]])
        rows = active[who[take]]
        current.iloc[rows] = candidates.to_numpy()[first[take]]
        score[rows] = best_score[take]
        evaded[rows[~best_det[take]]] = True
        keep = np.zeros(len(active), dtype=bool)
        keep[who[take & best_det]] = True                        # đã đi được một bước mà vẫn bị phát hiện
        active = active[keep]
    return current, evaded, queries


def adversarial_training(make_model: Callable, X_train: pd.DataFrame, y_train, attack: Callable,
                         rounds: int = 3, n_flows: int = 2_000, seed: int = config.RANDOM_STATE,
                         initial_model=None, callback: Callable | None = None) -> list[dict]:
    """Lặp: train → tấn công các flow tấn công của TẬP TRAIN → thêm mẫu đã né (giữ nhãn) → train lại.  (A13)

    make_model(): Pipeline chưa fit. attack(model, X) → (x_adv, evaded, queries) trên giá trị thô, ví dụ greedy_attack
    với model_oracle(model). Vòng 0 train trên (X_train, y_train). Vòng r = 1..rounds: lấy ngẫu nhiên (seed + r)
    n_flows flow tấn công của X_train mà mô hình vòng r − 1 phát hiện đúng, tấn công, thêm các flow đã né cùng nhãn
    gốc vào tập thêm, rồi train mô hình vòng r trên X_train cùng mọi dòng đã thêm từ vòng 1 đến r.
    So sánh với noise_augmentation cùng số mẫu, để biết khác biệt nằm ở cách chọn mẫu hay chỉ ở việc có thêm mẫu.
    initial_model: mô hình vòng 0 đã fit trên (X_train, y_train), để khỏi fit lại.
    Trả về list dict cho vòng 0..rounds: round, model, fit_seconds (0 nếu dùng initial_model), attack_seconds,
    n_attacked, n_evaded (vòng này), n_added (tổng số dòng đã thêm), added_X, added_y (các dòng thêm ở vòng này).
    callback(dict) gọi sau mỗi vòng.
    """
    from src.models import classifiers

    y_train = pd.Series(np.asarray(y_train), index=X_train.index)
    benign = classifiers.benign_label(y_train.unique())
    attack_rows = np.flatnonzero(y_train.to_numpy() != benign)
    model, seconds = (initial_model, 0.0) if initial_model is not None else _fit(make_model, X_train, y_train)
    results = [_round(0, model, seconds, 0.0, 0, 0, [X_train.iloc[:0]], [y_train.iloc[:0]])]
    _notify(callback, results[-1])
    added_X, added_y = [], []
    for r in range(1, rounds + 1):
        rng = np.random.default_rng(seed + r)
        pool = rng.permutation(attack_rows)[:3 * n_flows]          # đủ dư để còn n_flows flow bị phát hiện
        detected, _ = model_oracle(model)(X_train.iloc[pool])
        chosen = pool[np.asarray(detected)][:n_flows]
        start = time.perf_counter()
        x_adv, evaded, _ = attack(model, X_train.iloc[chosen])
        attack_seconds = time.perf_counter() - start
        added_X.append(x_adv[evaded])
        added_y.append(y_train.iloc[chosen][evaded])
        model, seconds = _fit(make_model, pd.concat([X_train, *added_X]), pd.concat([y_train, *added_y]))
        results.append(_round(r, model, seconds, attack_seconds, len(chosen), int(evaded.sum()), added_X, added_y))
        _notify(callback, results[-1])
    return results


def noise_augmentation(make_model: Callable, X_train: pd.DataFrame, y_train, counts: list[int], eps: float,
                       constraints: dict | None = None, seed: int = config.RANDOM_STATE, initial_model=None,
                       callback: Callable | None = None) -> list[dict]:
    """Đối chứng của adversarial_training: thêm cùng số mẫu nhưng chọn ngẫu nhiên, không hỏi mô hình.  (A13)

    Vòng r = 1..len(counts): lấy ngẫu nhiên (seed + r) counts[r − 1] flow tấn công của X_train, mỗi flow một điểm
    random_perturbation trong cùng miền ràng buộc (eps, constraints), giữ nhãn gốc; train lại trên X_train cùng mọi
    dòng đã thêm. initial_model như adversarial_training. Trả về list dict như adversarial_training (n_evaded
    luôn 0, attack_seconds là thời gian sinh nhiễu).
    """
    from src.models import classifiers

    y_train = pd.Series(np.asarray(y_train), index=X_train.index)
    benign = classifiers.benign_label(y_train.unique())
    attack_rows = np.flatnonzero(y_train.to_numpy() != benign)
    model, seconds = (initial_model, 0.0) if initial_model is not None else _fit(make_model, X_train, y_train)
    results = [_round(0, model, seconds, 0.0, 0, 0, [X_train.iloc[:0]], [y_train.iloc[:0]])]
    _notify(callback, results[-1])
    added_X, added_y = [], []
    for r, count in enumerate(counts, start=1):
        rng = np.random.default_rng(seed + r)
        chosen = rng.choice(attack_rows, size=min(count, len(attack_rows)), replace=False)
        start = time.perf_counter()
        added_X.append(random_perturbation(X_train.iloc[chosen], eps, constraints, rng))
        noise_seconds = time.perf_counter() - start
        added_y.append(y_train.iloc[chosen])
        model, seconds = _fit(make_model, pd.concat([X_train, *added_X]), pd.concat([y_train, *added_y]))
        results.append(_round(r, model, seconds, noise_seconds, len(chosen), 0, added_X, added_y))
        _notify(callback, results[-1])
    return results


def squeeze(X: pd.DataFrame, columns: list[str], base: float = 2.0) -> pd.DataFrame:
    """Feature squeezing (Xu và cộng sự, 2018) cho cột độ lớn: làm tròn xuống mốc lũy thừa của base.  (A13)

    x → base^⌊log_base(1 + x)⌋ − 1, tức 0, 1, 3, 7, 15... với base = 2: mọi giá trị trong một khoảng gấp base lần
    thành một. Nhiễu nhân (1 + ε) < base chỉ làm giá trị qua tối đa một mốc. Cột không có trong X bị bỏ qua.
    """
    if base <= 1:
        raise ValueError(f"base phải > 1, nhận {base}")
    out = X.copy()
    for col in columns:
        if col in out:
            value = out[col].to_numpy(dtype=float)
            level = np.floor(np.log1p(value) / np.log(base) + 1e-9)
            out[col] = np.power(base, level) - 1
    return out


def make_squeezed(model, columns: list[str], base: float = 2.0):
    """Pipeline sklearn: squeeze(columns, base) rồi model (chưa fit), áp dụng cả lúc fit lẫn lúc dự đoán.  (A13)"""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    step = FunctionTransformer(squeeze, kw_args={"columns": list(columns), "base": base})
    return Pipeline([("squeeze", step), ("model", model)])


def check_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Đối chiếu định nghĩa cột dẫn xuất và các giả định của project với dữ liệu (giá trị thô).  (A12)

    Mỗi dòng một kiểm tra: check, applies_to (điều kiện chọn dòng), rows (số dòng thoả điều kiện), share (tỉ lệ
    dòng đúng với kiểm tra trong số đó). Dòng cuối là tỉ lệ dòng không chèn được độ trễ (DURATION_IN bằng 0 không
    tăng được).
    """
    b, pkts = df[IN_BYTES].to_numpy(dtype=float), df[IN_PKTS].to_numpy(dtype=float)
    din, fd = df[DURATION_IN].to_numpy(dtype=float), df[FLOW_DURATION].to_numpy(dtype=float)
    longest = np.maximum(din, df[DURATION_OUT].to_numpy(dtype=float))
    every = np.ones(len(df), dtype=bool)
    sizes = df[list(SIZE_COLUMNS)].sum(axis=1).to_numpy()
    average = np.divide(b, pkts, out=np.zeros(len(df)), where=pkts > 0)
    counted = [IN_BYTES, IN_PKTS, DURATION_IN, FLOW_DURATION, THROUGHPUT, SECOND_BYTES]
    integer = np.logical_and.reduce([df[col].to_numpy(dtype=float) % 1 == 0 for col in counted])
    checks = [
        (f"{THROUGHPUT} = 8000 · ⌊{IN_BYTES} / ({DURATION_IN} + 1)⌋", "mọi dòng", every,
         df[THROUGHPUT].to_numpy(dtype=float) == 8000 * np.floor(b / (din + 1))),
        (f"{SECOND_BYTES} = {IN_BYTES}", f"{DURATION_IN} < 1000", din < 1000,
         df[SECOND_BYTES].to_numpy(dtype=float) == b),
        (f"{FLOW_DURATION} = 0", f"{DURATION_IN} = {DURATION_OUT} = 0", longest == 0, fd == 0),
        (f"{FLOW_DURATION} + max({DURATION_IN}, {DURATION_OUT}) = {_spaced(OVERFLOW_MS)} hoặc "
         f"{_spaced(OVERFLOW_MS - 1)}", f"max({DURATION_IN}, {DURATION_OUT}) > 0", longest > 0,
         np.isin(OVERFLOW_MS - (fd + longest), (0, 1))),
        (f"{', '.join(counted)} là số nguyên", "mọi dòng", every, integer),
        (f"tổng {len(SIZE_COLUMNS)} cột NUM_PKTS_* = {IN_PKTS} + OUT_PKTS", "mọi dòng", every,
         sizes == pkts + df["OUT_PKTS"].to_numpy(dtype=float)),
        (f"{MIN_PKT_LEN} ≤ {IN_BYTES} / {IN_PKTS}", f"{IN_PKTS} > 0", pkts > 0,
         df[MIN_PKT_LEN].to_numpy(dtype=float) <= average),
        (f"{DURATION_IN} = 0", "mọi dòng", every, din == 0),
    ]
    return pd.DataFrame([{"check": check, "applies_to": applies_to, "rows": int(mask.sum()),
                          "share": float(ok[mask].mean()) if mask.any() else np.nan}
                         for check, applies_to, mask, ok in checks])


# ------------------------------------------------------------------ hàm nội bộ

def _check_eps(eps: float) -> None:
    if not eps >= 0:
        raise ValueError(f"eps phải ≥ 0, nhận {eps}")


def _notify(callback, result: dict) -> None:
    if callback is not None:
        callback(result)


def _fit(make_model: Callable, X: pd.DataFrame, y: pd.Series):
    """(make_model() đã fit trên X, y; số giây fit)."""
    start = time.perf_counter()
    model = make_model().fit(X, y)
    return model, time.perf_counter() - start


def _round(r: int, model, fit_seconds: float, attack_seconds: float, n_attacked: int, n_evaded: int,
           added_X: list, added_y: list) -> dict:
    """Kết quả một vòng của adversarial_training, noise_augmentation."""
    return {"round": r, "model": model, "fit_seconds": fit_seconds, "attack_seconds": attack_seconds,
            "n_attacked": n_attacked, "n_evaded": n_evaded, "n_added": sum(len(x) for x in added_X) if r else 0,
            "added_X": added_X[-1], "added_y": added_y[-1]}


def _link_packets(out: pd.DataFrame, base: dict, eps: float) -> None:
    """k gói thêm, mỗi gói s byte (gói nhỏ nhất của flow): IN_BYTES tăng ít nhất k · s, cột NUM_PKTS_* của s tăng k."""
    if IN_PKTS not in out or IN_BYTES not in out:
        return
    size = base.get(MIN_PKT_LEN, np.zeros(len(out)))
    size = np.where(size > 0, size, MIN_PACKET_BYTES)
    added = np.minimum(out[IN_PKTS].to_numpy() - base[IN_PKTS], _floor(eps * base[IN_BYTES] / size))
    out[IN_PKTS] = base[IN_PKTS] + added
    out[IN_BYTES] = np.clip(np.maximum(out[IN_BYTES].to_numpy(), base[IN_BYTES] + added * size),
                            base[IN_BYTES], base[IN_BYTES] * (1 + eps))
    if all(col in out for col in SIZE_COLUMNS):
        which = np.searchsorted(SIZE_EDGES, size, side="left")   # s ≤ 128 → cột 0, 128 < s ≤ 256 → cột 1, ...
        for k, col in enumerate(SIZE_COLUMNS):
            out[col] = base[col] + np.where(which == k, added, 0)


def _set_stack(out: pd.DataFrame, x_adv: pd.DataFrame, base: dict, settable: dict) -> None:
    """Cột attacker_settable: TTL dịch cả MIN_TTL lẫn MAX_TTL, cửa sổ TCP chỉ ở flow TCP."""
    if "initial_ttl" in settable and MIN_TTL in out:
        target = np.clip(x_adv[MIN_TTL].to_numpy(dtype=float), 1, TTL_MAX)
        shift = np.where(base[MIN_TTL] > 0, target - base[MIN_TTL], 0)
        out[MIN_TTL] = base[MIN_TTL] + shift
        if MAX_TTL in out:
            out[MAX_TTL] = np.clip(base[MAX_TTL] + shift, 0, TTL_MAX)
    if "tcp_window" in settable and WINDOW in out:
        allowed = base[WINDOW] > 0
        if PROTOCOL in out:
            allowed &= base[PROTOCOL] == TCP
        out[WINDOW] = np.where(allowed, np.clip(x_adv[WINDOW].to_numpy(dtype=float), 0, WINDOW_MAX), base[WINDOW])


def _recompute(col: str, out: pd.DataFrame, base: dict) -> np.ndarray:
    """Cột dẫn xuất sau khi IN_BYTES, DURATION_IN đổi (công thức: configs/features.yaml → derived).

    Thông lượng, byte/giây: dòng có giá trị gốc đúng công thức thì tính lại đúng công thức. Dòng lệch giữ hệ số
    lệch: giá trị gốc nhân tỉ lệ thay đổi của công thức, phần thay đổi làm tròn về bội của unit để vẫn là giá trị
    hợp lệ (mọi giá trị thông lượng trong dữ liệu là bội của 8000). FLOW_DURATION_MILLISECONDS: giảm đúng bằng phần
    max(DURATION_IN, DURATION_OUT) tăng thêm (OVERFLOW_MS). Không đổi gì thì giữ nguyên giá trị gốc.
    """
    value0 = base[col]
    d, d0 = out[DURATION_IN].to_numpy(), base[DURATION_IN]
    if col == FLOW_DURATION:                    # OVERFLOW_MS − thời lượng, 0 khi thời lượng bằng 0
        other = base.get(DURATION_OUT, np.zeros(len(out)))
        longer = np.maximum(d, other) - np.maximum(d0, other)
        return np.where(value0 > 0, value0 - longer, value0)
    b, b0 = out[IN_BYTES].to_numpy(), base[IN_BYTES]
    ratio = np.divide(b, b0, out=np.ones(len(out)), where=b0 > 0)
    if col == THROUGHPUT:                       # 8000 · ⌊IN_BYTES / (DURATION_IN + 1)⌋ bps, DURATION_IN tính bằng ms
        exact, formula, unit = value0 == 8000 * np.floor(b0 / (d0 + 1)), 8000 * np.floor(b / (d + 1)), 8000
        scaled = value0 * ratio * (d0 + 1) / (d + 1)
    elif col == SECOND_BYTES:                   # IN_BYTES khi DURATION_IN dưới 1 giây
        exact, formula, unit = (value0 == b0) & (d0 < 1000) & (d < 1000), b, 1
        scaled = value0 * ratio * np.maximum(d0, 1000) / np.maximum(d, 1000)
    else:
        raise ValueError(f"Chưa có công thức tính lại cho cột dẫn xuất {col!r}")
    return np.where(exact, formula, value0 + unit * np.round((scaled - value0) / unit))


def _spaced(number: int) -> str:
    """4294967 → "4 294 967" (nhãn kiểm tra của check_derived)."""
    return f"{number:,}".replace(",", " ")


def _floor(value: np.ndarray) -> np.ndarray:
    """Làm tròn xuống số nguyên, bỏ qua sai số dấu phẩy động (x0 · 1,2 có thể ra 5,9999999 thay vì 6)."""
    return np.floor(value + 1e-9)


def _settable_options(group: str, x0: pd.DataFrame, values) -> list[np.ndarray] | None:
    """Các giá trị đặt được của một nhóm attacker_settable, mỗi giá trị một mảng theo dòng (None nếu thiếu cột)."""
    if group == "initial_ttl":
        if MIN_TTL not in x0:
            return None
        return [ttl_for_initial(x0[MIN_TTL].to_numpy(dtype=float), initial, values) for initial in values]
    if WINDOW not in x0:
        return None
    return [np.full(len(x0), float(value)) for value in values]


def ttl_for_initial(min_ttl: np.ndarray, initial: int, defaults) -> np.ndarray:
    """MIN_TTL quan sát được nếu máy gửi đổi TTL ban đầu thành initial.  (A12)

    TTL ban đầu hiện tại suy ra là giá trị mặc định nhỏ nhất ≥ MIN_TTL (64 cho MIN_TTL 62); số chặng tới cảm biến
    giữ nguyên, nên MIN_TTL mới = MIN_TTL − TTL ban đầu hiện tại + initial (62 → 30 với initial 32).
    """
    defaults = np.sort(np.asarray(defaults, dtype=float))
    current = defaults[np.minimum(np.searchsorted(defaults, min_ttl, side="left"), len(defaults) - 1)]
    return np.clip(min_ttl - current + initial, 1, TTL_MAX)


def _greedy_moves(now: pd.DataFrame, x0: pd.DataFrame, eps: float, constraints: dict, step: float):
    """Các bước sửa của greedy_attack từ điểm hiện tại now, mỗi bước một DataFrame cùng index (đã project)."""
    levels = np.minimum(np.arange(1, int(np.ceil(1 / step - 1e-9)) + 1) * step, 1.0)
    controllable = [col for col in constraints["attacker_controllable"] if col in now]
    for col in controllable:
        for level in levels:
            cand = now.copy()
            cand[col] = x0[col].to_numpy() * (1 + level * eps)
            yield project(cand, x0, eps, constraints)
    if controllable:
        cand = now.copy()
        for col in controllable:
            cand[col] = x0[col].to_numpy() * (1 + eps)
        yield project(cand, x0, eps, constraints)
    for group, values in (constraints.get("attacker_settable") or {}).items():
        options = _settable_options(group, x0, values)
        for option in options or []:
            cand = now.copy()
            cand[SETTABLE_COLUMNS[group][0]] = option
            yield project(cand, x0, eps, constraints)
