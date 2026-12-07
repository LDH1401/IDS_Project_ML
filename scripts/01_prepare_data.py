"""Bước 1: CSV gốc → làm sạch → ánh xạ nhãn → data/processed/{bộ}.parquet.  Phụ trách: A (A2); B (B1)

Chạy: python scripts/01_prepare_data.py --dataset all
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data  # noqa: E402

# Số flow giữ lại mỗi bộ; None = giữ toàn bộ. Lấy mẫu phân tầng, giữ toàn bộ lớp hiếm (data.subsample_stratified).
# UNSW giữ toàn bộ: 2,39 triệu flow vừa RAM; lấy mẫu sẽ bỏ mất phần lớn các lớp tấn công vốn chỉ chiếm 4%.
# CIC-2018 có 18,9 triệu flow, không nạp nổi vào RAM: lấy mẫu 1 triệu.
N_SUBSAMPLE = {"unsw": None, "cic2018": 1_000_000}


def prepare(dataset: str) -> None:
    lf = data.scan_raw(dataset)
    n = N_SUBSAMPLE[dataset]
    if n:
        drop = set(config.load_yaml("features")["drop"])
        dup_raw = data.duplicate_ratio(lf.select([c for c in lf.collect_schema().names() if c not in drop]))
        df = data.subsample_stratified(lf, n)
        plan = df.attrs["subsample"]
        n_raw = sum(c for c, _ in plan.values())
        print(f"{dataset}: lấy mẫu {n_raw:,} → {len(df):,} flow "
              f"(lớp không quá {data.MIN_PER_CLASS:,} dòng được giữ hết)")
        width = max(map(len, plan))
        for name, (c, q) in sorted(plan.items(), key=lambda kv: -kv[1][0]):
            print(f"    {name:<{width}}  {c:>12,} → {q:>9,}  ({q / c:.1%})")
        print(f"  tỉ lệ trùng lặp trên toàn bộ file gốc, trước khi lấy mẫu: {dup_raw:.2%}")
    else:
        df = lf.collect().to_pandas()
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
