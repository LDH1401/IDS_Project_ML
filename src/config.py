"""Cấu hình chung: đường dẫn, seed, tên cột, đọc file YAML trong configs/.  Phụ trách: A (A1)

Mọi module khác lấy đường dẫn từ đây; không ghi cứng đường dẫn trong code hay notebook.
Trên Kaggle: đặt biến môi trường IDS_DATA_DIR (và IDS_RESULTS_DIR) TRƯỚC khi import src.
"""
from __future__ import annotations

import copy
import os
import re
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"

DATA_DIR = Path(os.environ.get("IDS_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

RESULTS_DIR = Path(os.environ.get("IDS_RESULTS_DIR", ROOT / "results"))
PREDS_DIR = RESULTS_DIR / "preds"
MODELS_DIR = RESULTS_DIR / "models"
SHAP_DIR = RESULTS_DIR / "shap"         # giá trị SHAP (A9); preds/, models/, shap/ không lên Git
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

RANDOM_STATE = 42

DATASETS = ("unsw", "cic2018")          # hai bộ chính: mọi kịch bản S1–S4
EXTRA_DATASETS = ("toniot",)            # C8: chỉ dùng cho S4 trên nhiều cặp mạng (src/cross.py)
ALL_DATASETS = (*DATASETS, *EXTRA_DATASETS)
RAW_FILES = {
    "unsw": "NF-UNSW-NB15-v2.csv",
    "cic2018": "NF-CSE-CIC-IDS2018-v2.csv",
    "toniot": "NF-ToN-IoT-v2.csv",
}

# Tên cột trong data/processed/*.parquet (xem data/README.md)
ID_COL = "row_id"
ATTACK_COL = "Attack"           # tên tấn công gốc
LABEL_BIN = "label_bin"         # 0 = Benign, 1 = tấn công
LABEL_FAMILY = "label_family"   # họ tấn công chung, xem configs/label_mapping.yaml
BENIGN = "benign"               # giá trị label_family của traffic bình thường
UNKNOWN = "unknown"             # cảnh báo "chưa xác định" của hệ lai

SPLIT_VALUES = ("train", "cal", "test", "drop")

_NAME_PART = re.compile(r"^[A-Za-z0-9-]+$")


def check_dataset(dataset: str) -> None:
    if dataset not in ALL_DATASETS:
        raise ValueError(f"dataset phải là một trong {ALL_DATASETS}, nhận được {dataset!r}")


def other_dataset(dataset: str) -> str:
    """Bộ còn lại trong hai bộ chính, dùng cho kịch bản S4 (train bộ này, test bộ kia)."""
    if dataset not in DATASETS:
        raise ValueError(f"S4 gốc chỉ có hai bộ {DATASETS}, nhận được {dataset!r}; với ba mạng dùng src/cross.py")
    return next(d for d in DATASETS if d != dataset)


def check_name_part(part: str) -> None:
    """Mỗi phần trong tên file chỉ gồm chữ, số, dấu gạch ngang (dấu gạch dưới để ngăn cách)."""
    if not _NAME_PART.match(part):
        raise ValueError(f"{part!r}: mỗi phần của tên file chỉ dùng chữ, số và dấu gạch ngang")


def raw_path(dataset: str) -> Path:
    check_dataset(dataset)
    return RAW_DIR / RAW_FILES[dataset]


@lru_cache(maxsize=None)
def _load_yaml_cached(name: str) -> dict:
    with open(CONFIGS_DIR / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_yaml(name: str) -> dict:
    """Đọc configs/<name>.yaml, ví dụ load_yaml("features"). Trả về bản sao, sửa thoải mái."""
    return copy.deepcopy(_load_yaml_cached(name))


def ensure_dirs(*dirs: Path) -> None:
    """Tạo thư mục nếu chưa có. Mặc định tạo các thư mục kết quả.

    Không tự tạo thư mục dữ liệu, vì trên Kaggle /kaggle/input là chỉ đọc.
    """
    for d in dirs or (PREDS_DIR, MODELS_DIR, SHAP_DIR, METRICS_DIR, FIGURES_DIR, LOGS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)
