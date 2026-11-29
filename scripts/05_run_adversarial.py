"""Bước 5: tấn công đối kháng và phòng vệ.  Phụ trách: A (A12, A13); B (B12)

Mức 1 (A12): tấn công bộ phân loại, đo Recall theo ε.
Mức 2 (B12): cho các flow đã né bộ phân loại đi qua bộ phát hiện bất thường, đo tỉ lệ bị bắt lại.
Mức 3 (C3, tuỳ chọn): tấn công thích ứng nhắm cả hệ lai.

Chạy: python scripts/05_run_adversarial.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import attacks, config, splits, tracking  # noqa: E402,F401

EPS_LIST = (0.0, 0.05, 0.10, 0.20, 0.50)
ATTACKED_MODELS = ("svm", "rf", "xgb")
SCENARIO = "S2"
N_ATTACK_FLOWS = 1_000    # chỉ tấn công một phần nhỏ vì mỗi flow cần nhiều truy vấn


def main() -> None:
    config.ensure_dirs()
    # TODO (A12), với mỗi bộ dữ liệu và mỗi mô hình trong ATTACKED_MODELS:
    #   1. parts = splits.load_scenario(dataset, SCENARIO); train mô hình như ở bước 3
    #   2. chọn N_ATTACK_FLOWS flow tấn công trong test mà mô hình đang phát hiện ĐÚNG
    #   3. với mỗi eps trong EPS_LIST: attacks.random_attack và attacks.greedy_attack
    #      → tỉ lệ né thành công, số truy vấn trung bình
    #   4. lưu bảng results/metrics/a12_recall-vs-eps.csv; lưu các flow đã né để B dùng (B12)
    # TODO (A13): attacks.adversarial_training lặp 2–3 vòng, so sánh với tăng cường bằng nhiễu ngẫu nhiên
    # TODO (B12): đưa các flow đã né qua bộ phát hiện bất thường, tính tỉ lệ bị bắt lại
    raise NotImplementedError("A12/A13/B12: chưa cài đặt")


if __name__ == "__main__":
    main()
