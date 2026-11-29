"""Bước 1: CSV gốc → làm sạch → ánh xạ nhãn → data/processed/{bộ}.parquet.  Phụ trách: A (A2); B (B1)

Chạy: python scripts/01_prepare_data.py --dataset all
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data  # noqa: E402

# Kế hoạch mục 2.4: khoảng 1 triệu flow mỗi bộ, giữ toàn bộ lớp hiếm. None = giữ toàn bộ.
N_SUBSAMPLE = {"unsw": 1_000_000, "cic2018": 1_000_000}


def prepare(dataset: str) -> None:
    lf = data.scan_raw(dataset)
    n = N_SUBSAMPLE[dataset]
    df = data.subsample_stratified(lf, n) if n else lf.collect().to_pandas()
    df, stats = data.clean(df)
    df = data.map_labels(df, dataset)
    path = data.save_processed(df, dataset)
    print(f"{dataset}: {len(df):,} dòng → {path}")
    print(f"  thống kê làm sạch: {stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*config.DATASETS, "all"], default="all")
    args = parser.parse_args()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        prepare(dataset)


if __name__ == "__main__":
    main()
