"""Bước 2: tạo file chia cho S1, S2, S3-<họ>, S4 của cả hai bộ.  Phụ trách: B (B4)

Chạy: python scripts/02_make_splits.py
      Bộ thứ ba (C8): --dataset toniot, chỉ tạo file chia S4 ("all" chỉ gồm hai bộ chính)
      --only-s4: với hai bộ chính cũng chỉ tạo S4, đủ cho C8 và đỡ tốn thời gian, dung lượng
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, splits  # noqa: E402

# Các họ làm zero-day ở S3 (B4, chốt sau EDA A3, B2; số liệu ở data/README.md mục 3).
# Tiêu chí: sau khi khử trùng lặp, họ bị giấu còn ít nhất MIN_S3_FLOWS flow, để Detection Rate trên họ đó
# có sai số chuẩn không quá khoảng 1,6 điểm phần trăm.
# CIC-2018: bỏ bot-backdoor của bản nháp (chỉ còn 119 flow phân biệt), thay bằng other (Infilteration,
# 4.644 flow). Không chọn exploit-web (2.206 flow) vì 72% số flow của họ này có đặc trưng giống hệt một flow
# dos: giấu đi thì vẫn bị bắt như dos, không còn là zero-day thật. Lưu ý: 34% flow Infilteration giống hệt
# một flow Benign ở train/cal, không mô hình nào phát hiện được, nên Detection Rate trên họ này tối đa ~66%.
S3_FAMILIES = {
    "unsw": ["dos", "exploit-web", "recon"],
    "cic2018": ["dos", "bruteforce", "other"],
}
MIN_S3_FLOWS = 1_000


def make_all(dataset: str, only_s4: bool = False) -> None:
    df = data.load_processed(dataset)
    plans = {"S4": splits.make_s4(df)}
    if dataset in config.DATASETS and not only_s4:      # bộ thứ ba (config.EXTRA_DATASETS) chỉ dùng cho S4
        plans = {
            "S1": splits.make_s1(df),
            "S2": splits.make_s2(df),
            **plans,
            **{f"S3-{fam}": splits.make_s3(df, fam) for fam in S3_FAMILIES[dataset]},
        }
    for scenario, split in plans.items():
        split = splits.add_calibration(split, df)
        path = splits.save_split(split, df, dataset, scenario)
        counts = split.value_counts()
        summary = " · ".join(f"{name} {counts.get(name, 0):,}" for name in config.SPLIT_VALUES)
        print(f"{dataset} {scenario}: {summary} → {path.name}")
        if scenario.startswith("S3-"):
            family = scenario.removeprefix("S3-")
            n_held = int(((split == "test") & (df[config.LABEL_FAMILY] == family)).sum())
            note = "" if n_held >= MIN_S3_FLOWS else f"  CẢNH BÁO: ít hơn {MIN_S3_FLOWS:,} flow"
            print(f"    họ bị giấu {family}: {n_held:,} flow ở test{note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.ALL_DATASETS, "all"], default="all")
    parser.add_argument("--only-s4", action="store_true", help="chỉ tạo file chia S4 (C8)")
    args = parser.parse_args()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        make_all(dataset, args.only_s4)


if __name__ == "__main__":
    main()
