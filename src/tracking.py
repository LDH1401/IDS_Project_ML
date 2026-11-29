"""Lưu/đọc dự đoán và ghi nhật ký thí nghiệm theo đúng quy ước tên file.  Phụ trách: B (dùng chung)

Tên file dự đoán: results/preds/{bộ}_{kịch bản}_{mô hình}.parquet
    bộ:        unsw | cic2018   (với S4: bộ dùng để TRAIN)
    kịch bản:  S1 | S2 | S3-<họ> | S4
    mô hình:   lr, nb, knn, dt, svm, rf, xgb, iforest, ocsvm, lof, kmeans, hybrid, ...
Nhật ký: results/logs/experiments_A.csv và experiments_B.csv (mỗi người một file, tránh xung đột Git).
"""
from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

LOG_FIELDS = ["time", "who", "task", "dataset", "scenario", "model", "params", "metrics", "note"]


def pred_path(dataset: str, scenario: str, model: str) -> Path:
    config.check_dataset(dataset)
    config.check_name_part(scenario)
    config.check_name_part(model)
    return config.PREDS_DIR / f"{dataset}_{scenario}_{model}.parquet"


def parse_pred_name(path: str | Path) -> dict:
    """'unsw_S3-dos_hybrid.parquet' → {'dataset': 'unsw', 'scenario': 'S3-dos', 'model': 'hybrid'}"""
    dataset, scenario, model = Path(path).stem.split("_")
    return {"dataset": dataset, "scenario": scenario, "model": model}


def save_preds(dataset: str, scenario: str, model: str, row_id, y_true, y_pred, score=None) -> Path:
    """Lưu dự đoán trên tập test. score: điểm 'là tấn công' (càng cao càng nghi ngờ), có thể bỏ trống."""
    df = pd.DataFrame({
        config.ID_COL: np.asarray(row_id),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    })
    if score is not None:
        df["score"] = np.asarray(score, dtype=float)
    path = pred_path(dataset, scenario, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_preds(dataset: str, scenario: str, model: str) -> pd.DataFrame:
    return pd.read_parquet(pred_path(dataset, scenario, model))


def _json(obj) -> str:
    # numpy scalar → số Python; thứ khác không chuyển được → chuỗi
    return json.dumps(obj or {}, ensure_ascii=False,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))


def log_experiment(who: str, task: str, dataset: str, scenario: str, model: str,
                   params: dict | None = None, metrics: dict | None = None, note: str = "") -> Path:
    """Ghi một dòng vào results/logs/experiments_{who}.csv. who = "A" hoặc "B"; task = mã nhiệm vụ."""
    if who not in ("A", "B"):
        raise ValueError("who phải là 'A' hoặc 'B'")
    path = config.LOGS_DIR / f"experiments_{who}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    row = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "who": who, "task": task, "dataset": dataset, "scenario": scenario, "model": model,
        "params": _json(params), "metrics": _json(metrics), "note": note,
    }
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return path


def load_experiments() -> pd.DataFrame:
    """Gộp nhật ký của A và B (dùng trong notebook C01)."""
    frames = [pd.read_csv(p) for p in sorted(config.LOGS_DIR.glob("experiments_*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=LOG_FIELDS)
