"""S4 trên ba mạng: lối tắt nào riêng của một mạng, lối tắt nào mang tính hệ thống.  Phụ trách: A (C8)

S4 gốc (splits.load_scenario) chỉ có hai chiều UNSW ↔ CIC-2018, nên khi một nhóm cột gây hại ở S4 thì không biết đó là
chuyện riêng của một mạng hay chuyện chung của dữ liệu giả lập. Thêm NF-ToN-IoT-v2 thì có sáu chiều (train một mạng,
test từng mạng còn lại) và ba lượt train trên hai mạng, test trên mạng thứ ba.

    frames = {ds: load_network(ds) for ds in NETWORKS}
    train = training_set(frames, "unsw+toniot")                      # "unsw": train trên một mạng
    tests = {t: frames[t] for t in targets("unsw+toniot")}           # {"cic2018": ...}
    transfer = rule_transfer(frames, group_columns(frames["unsw"]))  # quy tắc của từng nhóm cột, trong và ngoài mạng
    effect = group_effect(runs)                                      # bỏ từng nhóm thì S4 tăng hay giảm
    classify_groups(transfer, effect)                                # bảng phân loại

Hai bằng chứng độc lập cho mỗi nhóm cột trong features.yaml → shortcut_candidates:
1. Quy tắc (rule_transfer): một cây quyết định nhỏ chỉ thấy nhóm cột đó, train trên một mạng. "Tách tốt" khi ROC-AUC
   trên phần giữ lại của chính mạng đó ≥ STRONG_AUC; "chuyển được" khi ROC-AUC trên mạng khác ≥ TRANSFER_AUC.
2. Mô hình (group_effect): bỏ nhóm cột khỏi XGBoost đủ cột thì ROC-AUC trên mạng khác đổi thế nào, so theo cặp trên
   cùng tập con của tập train.
Ba ngưỡng STRONG_AUC, TRANSFER_AUC, MIN_EFFECT và quy tắc phân loại (verdict) được chốt trước khi có kết quả của ba
mạng, để không chọn ngưỡng theo kết quả.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src import config, data, explain, preprocessing, splits

NETWORKS = config.ALL_DATASETS
SOURCES = (*NETWORKS, *("+".join(pair) for pair in combinations(NETWORKS, 2)))   # một mạng, rồi hai mạng
NETWORK_NAMES = {"unsw": "UNSW-NB15", "cic2018": "CIC-2018", "toniot": "ToN-IoT"}
LABS = {"unsw": "UNSW Canberra", "toniot": "UNSW Canberra", "cic2018": "CIC"}      # nơi dựng mạng giả lập

STRONG_AUC = 0.70       # nhóm cột "tách tốt" Benign và tấn công trong một mạng
TRANSFER_AUC = 0.60     # quy tắc học ở mạng này còn dùng được trên mạng khác; ≤ 1 − giá trị này là đảo chiều
MIN_EFFECT = 0.01       # thay đổi ROC-AUC trung bình nhỏ hơn mức này coi như không đổi
RULE_PARAMS = {"max_leaf_nodes": 64, "min_samples_leaf": 50, "class_weight": "balanced"}

# Kết quả phân loại một nhóm cột (verdict)
WEAK = "yếu ở mọi mạng"
ONE_NETWORK = "lối tắt riêng của một mạng"
ONE_RULE_PER_LAB = "lối tắt riêng của từng phòng thí nghiệm"
SYSTEMATIC = "lối tắt mang tính hệ thống"
SHARED = "tín hiệu chung"
MIXED = "chưa rõ"
UP, DOWN, FLAT = "tăng", "giảm", "không rõ"


# ------------------------------------------------------------------ các chiều train → test
def members(source: str) -> tuple[str, ...]:
    """Các mạng dùng để train: "unsw" → ("unsw",); "unsw+toniot" → ("unsw", "toniot")."""
    if source not in SOURCES:
        raise ValueError(f"source phải là một trong {SOURCES}, nhận được {source!r}")
    return tuple(source.split("+"))


def targets(source: str) -> tuple[str, ...]:
    """Các mạng dùng để test: mọi mạng không có trong source."""
    return tuple(n for n in NETWORKS if n not in members(source))


# ------------------------------------------------------------------ dữ liệu
def load_network(dataset: str) -> pd.DataFrame:
    """Flow đã khử trùng lặp của một mạng, theo thứ tự row_id, kèm cột "split" ("train" hoặc "cal") của file chia S4.

    Cùng các dòng với splits.load_scenario(dataset, "S4"), nhưng lọc bản trùng ngay lúc đọc: CIC-2018 còn 2,0 trong
    18,9 triệu dòng, nên nạp cả ba mạng chỉ tốn vài GB RAM.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    split = splits.load_split(dataset, "S4")
    split = split[split["split"] != "drop"]
    wanted = pc.field(config.ID_COL).isin(pa.array(split[config.ID_COL].to_numpy()))
    df = pd.read_parquet(data.processed_path(dataset), filters=wanted)
    out = df.merge(split, on=config.ID_COL, validate="one_to_one")
    if len(out) != len(split):
        raise ValueError(f"{dataset}: file chia S4 có {len(split):,} dòng nhưng chỉ khớp {len(out):,} dòng dữ liệu; "
                         "chạy lại bước 2")
    return out


def training_set(frames: dict[str, pd.DataFrame], source: str, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Tập train của một chiều S4.

    Một mạng: mọi dòng "train" của mạng đó, đúng tập train của S4 gốc. Hai mạng: mỗi mạng góp cùng số flow Benign và
    cùng số flow tấn công (bằng số của mạng có ít hơn). Nếu gộp nguyên, tỉ lệ tấn công của hai mạng khác nhau (UNSW
    5,5%, ToN-IoT 59%) nên mô hình đoán được nhãn chỉ bằng cách nhận ra flow thuộc mạng nào: thêm một lối tắt mới.
    """
    parts = [frames[n][frames[n]["split"] == "train"].drop(columns="split") for n in members(source)]
    if len(parts) == 1:
        return parts[0]
    quota = {label: min(int((p[config.LABEL_BIN] == label).sum()) for p in parts) for label in (0, 1)}
    chosen = [p[p[config.LABEL_BIN] == label].sample(n, random_state=seed)
              for p in parts for label, n in quota.items()]
    return pd.concat(chosen, ignore_index=True)


def benign(frame: pd.DataFrame) -> pd.DataFrame:
    """Flow Benign của một mạng: phần "train" rồi phần "cal", đúng thứ tự notebook B04 dùng để so hai mạng (B10)."""
    parts = pd.concat([frame[frame["split"] == name] for name in ("train", "cal")], ignore_index=True)
    return parts[parts[config.LABEL_BIN] == 0].drop(columns="split").reset_index(drop=True)


def describe(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mỗi mạng một dòng: số flow sau khử trùng lặp, tỉ lệ tấn công, số flow của từng họ."""
    families = list(config.load_yaml("label_mapping")["families"])
    rows = {}
    for name, df in frames.items():
        counts = df[config.LABEL_FAMILY].astype(str).value_counts()
        rows[name] = {"n_flows": len(df), "attack_share": float((df[config.LABEL_BIN] == 1).mean()),
                      **{family: int(counts.get(family, 0)) for family in families}}
    return pd.DataFrame(rows).T.rename_axis("network")


def overlap(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mỗi chiều một dòng: bao nhiêu flow của mạng test giống hệt (ở mọi đặc trưng) một flow của mạng train.

    n_identical: số flow như vậy; n_same_label: trong đó có một flow trùng cùng label_bin. Con số lớn nghĩa là S4 của
    chiều đó bị rò rỉ dữ liệu, không còn đo khả năng chuyển mạng. So bằng giá trị băm của từng dòng.
    """
    columns = preprocessing.feature_columns(next(iter(frames.values())).drop(columns="split", errors="ignore"))
    keys = {name: pd.DataFrame({"key": pd.util.hash_pandas_object(df[columns], index=False).to_numpy(),
                                "attack": df[config.LABEL_BIN].to_numpy()}) for name, df in frames.items()}
    rows = []
    for source in frames:
        labels = keys[source].groupby("key")["attack"].agg(["min", "max"])       # một vectơ có thể mang cả hai nhãn
        for test in frames:
            if test == source:
                continue
            twin = keys[test].join(labels, on="key", how="inner")
            same = (twin["attack"] == twin["min"]) | (twin["attack"] == twin["max"])
            rows.append({"source": source, "test": test, "n_test": len(keys[test]), "n_identical": len(twin),
                         "n_same_label": int(same.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ bằng chứng 1: quy tắc của từng nhóm cột
def group_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """{nhóm nghi là lối tắt: các cột của nhóm có trong df}, theo features.yaml → shortcut_candidates."""
    groups = config.load_yaml("features")["shortcut_candidates"]
    found = {name: [c for c in cols if c in df.columns] for name, cols in groups.items()}
    return {name: cols for name, cols in found.items() if cols}


def rule_transfer(frames: dict[str, pd.DataFrame], column_sets: dict[str, list[str]], sources=SOURCES,
                  seed: int = config.RANDOM_STATE, n_jobs: int = -1) -> pd.DataFrame:
    """Quy tắc chỉ dựa vào vài cột, học ở mạng này, còn đúng trên mạng khác không?

    Mỗi (nguồn, bộ cột) train một cây quyết định nhỏ (RULE_PARAMS) với nhãn nhị phân. Nguồn là một mạng: train trên
    70% số flow (chia như S2), test trên 30% còn lại của chính mạng đó và trên toàn bộ từng mạng kia. Nguồn là hai
    mạng: train trên training_set, test trên mạng thứ ba. Trả về mỗi dòng một (name, source, test) với roc_auc: 0,5
    là không tách được, gần 1 là quy tắc còn đúng, dưới 0,5 là quy tắc đảo chiều.
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier

    rows = []
    for source in sources:
        if len(members(source)) == 1:
            held = splits.holdout(frames[source], seed=seed)
            fit_on = frames[source][~held]
            tests = {source: frames[source][held], **{t: frames[t] for t in targets(source)}}
        else:
            fit_on = training_set(frames, source, seed)
            tests = {t: frames[t] for t in targets(source)}
        y = fit_on[config.LABEL_BIN].to_numpy()

        def one(name: str, columns: list[str]) -> list[dict]:
            tree = DecisionTreeClassifier(**RULE_PARAMS, random_state=seed).fit(_matrix(fit_on, columns), y)
            return [{"name": name, "columns": " ".join(columns), "source": source, "test": test,
                     "roc_auc": float(roc_auc_score(df[config.LABEL_BIN],
                                                    tree.predict_proba(_matrix(df, columns))[:, 1])),
                     "n_leaves": int(tree.get_n_leaves()), "n_train": len(y)} for test, df in tests.items()]

        # cây của sklearn nhả GIL khi fit, nên nhiều luồng dùng chung dữ liệu mà không phải sao chép
        done = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(one)(k, v) for k, v in column_sets.items())
        rows += [row for part in done for row in part]
    return pd.DataFrame(rows)


def top_values(frames: dict[str, pd.DataFrame], columns: list[str], k: int = 3) -> pd.DataFrame:
    """k giá trị phổ biến nhất của từng cột theo mạng và nhãn: cho thấy quy tắc của mỗi mạng dựa vào giá trị nào."""
    categorical = set(config.load_yaml("features")["categorical"])
    rows = []
    for network, df in frames.items():
        for label, part in df.groupby(config.LABEL_BIN):
            for column in columns:
                values = np.floor(part[column]) if column in categorical else part[column]
                share = values.value_counts(normalize=True).head(k)
                rows += [{"network": network, "label": "tấn công" if label else "Benign", "column": column,
                          "rank": i, "value": float(v), "share": float(p)}
                         for i, (v, p) in enumerate(share.items(), 1)]
    return pd.DataFrame(rows)


def _matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Giá trị đưa vào cây: cột phân loại lấy phần nguyên, giá trị quá lớn bị chặn, như tiền xử lý của mô hình (A5)."""
    categorical = set(config.load_yaml("features")["categorical"])
    values = [np.floor(df[c].to_numpy(dtype=np.float64)) if c in categorical else df[c].to_numpy(dtype=np.float64)
              for c in columns]
    return np.minimum(np.column_stack(values), preprocessing.FLOAT32_MAX).astype(np.float32)


# ------------------------------------------------------------------ bằng chứng 2: bỏ nhóm cột khỏi mô hình
def group_effect(runs: pd.DataFrame, metrics: tuple[str, ...] = ("roc_auc", "pr_auc")) -> pd.DataFrame:
    """Bỏ từng nhóm cột thì kết quả trên mạng khác đổi bao nhiêu.

    runs: mỗi dòng một (source, test, dropped, repeat) với các cột metrics, như explain.shortcut_ablation trả về;
    repeat 0 train trên toàn bộ tập train, repeat ≥ 1 trên các tập con chung cho mọi cách bỏ. Trả về mỗi dòng một
    (source, test, dropped), dropped khác explain.NO_GROUP; với mỗi thước đo m:
        {m}_base, {m}         giá trị khi đủ cột và khi bỏ nhóm, train trên toàn bộ
        {m}_diff, _min, _max  chênh lệch trên cùng tập con: trung bình, nhỏ nhất, lớn nhất
        {m}_n_up              số tập con mà bỏ nhóm thì tăng
    effect: UP (tăng ở mọi tập con, trung bình ≥ MIN_EFFECT), DOWN (giảm ở mọi tập con, trung bình ≤ −MIN_EFFECT) hoặc
    FLAT, theo metrics[0]. Các dòng xếp theo thứ tự SOURCES.
    """
    keys = ["source", "test", "dropped", "repeat"]
    if runs.duplicated(keys).any():
        raise ValueError(f"runs có hai dòng cho cùng {keys}: giữ dòng mới nhất trước khi gọi")
    place = {name: i for i, name in enumerate(SOURCES)}
    runs = runs.sort_values(["source", "test"], key=lambda column: column.map(place), kind="stable")
    parts = {key: part.set_index("repeat")[list(metrics)].sort_index()
             for key, part in runs.groupby(keys[:3], sort=False)}
    rows = []
    for (source, test, dropped), part in parts.items():
        if dropped == explain.NO_GROUP:
            continue
        base = parts[source, test, explain.NO_GROUP]
        if not part.index.equals(base.index):
            raise ValueError(f"{source} → {test}: cách bỏ {dropped!r} và mốc đủ cột có các lần train khác nhau")
        row = {"source": source, "test": test, "dropped": dropped, "n_repeats": int((part.index > 0).sum())}
        for m in metrics:
            diff = (part[m] - base[m])[part.index > 0]
            row |= {f"{m}_base": base.loc[0, m], m: part.loc[0, m], f"{m}_diff": diff.mean(), f"{m}_min": diff.min(),
                    f"{m}_max": diff.max(), f"{m}_n_up": int((diff > 0).sum())}
        row["effect"] = _direction(row[f"{metrics[0]}_min"], row[f"{metrics[0]}_diff"], row[f"{metrics[0]}_max"])
        rows.append(row)
    return pd.DataFrame(rows)


def _direction(low: float, mean: float, high: float) -> str:
    if low > 0 and mean >= MIN_EFFECT:
        return UP
    if high < 0 and mean <= -MIN_EFFECT:
        return DOWN
    return FLAT


# ------------------------------------------------------------------ phân loại
def verdict(inside: dict[str, float], outside: dict[tuple[str, str], float]) -> str:
    """Phân loại một nhóm cột từ kết quả của rule_transfer.

    inside: {mạng: ROC-AUC trong chính mạng đó}; outside: {(mạng học, mạng test): ROC-AUC}. Chỉ xét quy tắc của các
    mạng mà nhóm cột tách tốt:
    - WEAK: không mạng nào tách tốt.
    - ONE_NETWORK: đúng một mạng tách tốt, quy tắc không chuyển được sang mạng nào.
    - SHARED: ít nhất hai mạng tách tốt, và quá nửa số quy tắc chuyển được sang mọi mạng kia.
    - ONE_RULE_PER_LAB: có quy tắc chuyển được, nhưng chỉ giữa các mạng cùng phòng thí nghiệm (LABS).
    - SYSTEMATIC: ít nhất hai mạng tách tốt, không quy tắc nào chuyển được: mạng nào cũng có một quy tắc riêng.
    - MIXED: các trường hợp còn lại.
    """
    strong = [n for n in NETWORKS if inside[n] >= STRONG_AUC]
    if not strong:
        return WEAK
    kept = {n: [t for t in targets(n) if outside[n, t] >= TRANSFER_AUC] for n in strong}
    moved = [(n, t) for n in strong for t in kept[n]]
    if not moved:
        return ONE_NETWORK if len(strong) == 1 else SYSTEMATIC
    if len(strong) >= 2 and sum(len(kept[n]) == len(targets(n)) for n in strong) > len(strong) / 2:
        return SHARED
    if all(LABS[n] == LABS[t] for n, t in moved):
        return ONE_RULE_PER_LAB
    return MIXED


def classify_groups(transfer: pd.DataFrame, effect: pd.DataFrame) -> pd.DataFrame:
    """Bảng phân loại: mỗi nhóm cột một dòng, ghép hai bằng chứng (chỉ dùng các nguồn train trên một mạng).

    in_{mạng}: ROC-AUC của quy tắc trong mạng đó; {a}->{b}: ROC-AUC của quy tắc học ở a, test ở b; n_strong: số mạng
    tách tốt; n_up, n_down: số chiều S4 (trong sáu) mà bỏ nhóm thì mô hình tốt lên, kém đi; up_from: các mạng nguồn mà
    bỏ nhóm thì tốt lên ở ít nhất một chiều và không kém đi ở chiều nào; verdict: xem hàm verdict.
    """
    auc = transfer.set_index(["name", "source", "test"])["roc_auc"]
    rows = []
    for name in dict.fromkeys(transfer["name"]):
        inside = {n: float(auc[name, n, n]) for n in NETWORKS}
        outside = {(n, t): float(auc[name, n, t]) for n in NETWORKS for t in targets(n)}
        part = effect[(effect["dropped"] == name) & effect["source"].isin(NETWORKS)]
        by_source = part.groupby("source")["effect"].agg(set)
        up_from = [n for n in NETWORKS if n in by_source.index and UP in by_source[n] and DOWN not in by_source[n]]
        rows.append({"group": name, **{f"in_{n}": v for n, v in inside.items()},
                     **{f"{n}->{t}": v for (n, t), v in outside.items()},
                     "n_strong": sum(v >= STRONG_AUC for v in inside.values()),
                     "n_up": int((part["effect"] == UP).sum()), "n_down": int((part["effect"] == DOWN).sum()),
                     "up_from": " ".join(up_from), "verdict": verdict(inside, outside)})
    return pd.DataFrame(rows).set_index("group")
