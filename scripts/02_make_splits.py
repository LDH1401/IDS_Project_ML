"""Bước 2: tạo file chia cho S1, S2, S3-<họ>, S4 của cả hai bộ.  Phụ trách: B (B4)

Chạy: python scripts/02_make_splits.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data, splits  # noqa: E402

# Các họ đủ lớn để làm zero-day ở S3. BẢN NHÁP: chốt sau khi xem EDA (A3, B2).
S3_FAMILIES = {
    "unsw": ["dos", "exploit-web", "recon"],
    "cic2018": ["dos", "bruteforce", "bot-backdoor"],
}


def make_all(dataset: str) -> None:
    df = data.load_processed(dataset)
    plans = {
        "S1": splits.make_s1(df),
        "S2": splits.make_s2(df),
        "S4": splits.make_s4(df),
        **{f"S3-{fam}": splits.make_s3(df, fam) for fam in S3_FAMILIES[dataset]},
    }
    for scenario, split in plans.items():
        split = splits.add_calibration(split, df)
        path = splits.save_split(split, df, dataset, scenario)
        counts = split.value_counts().to_dict()
        print(f"{dataset} {scenario}: {counts} → {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    args = parser.parse_args()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        make_all(dataset)


if __name__ == "__main__":
    main()
