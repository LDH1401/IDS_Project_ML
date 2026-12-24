"""Bước 1: CSV gốc → làm sạch → ánh xạ nhãn → data/processed/{bộ}.parquet.  Phụ trách: A (A2); B (B1)

Chạy: python scripts/01_prepare_data.py --dataset all
      Bộ thứ ba, chỉ dùng cho S4 trên ba mạng (C8): --dataset toniot ("all" chỉ gồm hai bộ chính)
      Máy ít RAM: python scripts/01_prepare_data.py --dataset cic2018 --subsample 1000000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data  # noqa: E402

# Số flow giữ lại mỗi bộ; None = giữ toàn bộ. Từ C6 cả hai bộ giữ toàn bộ.
# CIC-2018 có 18,9 triệu flow: nạp cả file cần máy nhiều RAM, chạy trên Colab High-RAM (README, mục chạy trên
# Google Colab). Máy ít RAM thì thêm --subsample N: lấy mẫu phân tầng N flow, giữ toàn bộ lớp hiếm
# (data.subsample_stratified). Trước C6, CIC-2018 dùng mẫu N = 1.000.000.
N_SUBSAMPLE = {"unsw": None, "cic2018": None, "toniot": None}


def load(dataset: str, n: int | None):
    """Đọc CSV gốc: cả file (n = None) hoặc mẫu phân tầng n flow."""
    lf = data.scan_raw(dataset)
    drop = set(config.load_yaml("features")["drop"])
    keep = [c for c in lf.collect_schema().names() if c not in drop]
    if not n:
        # Bỏ sẵn các cột drop trước khi nạp (hai cột IP dạng chuỗi tốn RAM nhất); data.clean cũng bỏ đúng các
        # cột này nên kết quả không đổi.
        return lf.select(keep).collect(engine="streaming").to_pandas()
    dup_raw = data.duplicate_ratio(lf.select(keep))
    df = data.subsample_stratified(lf, n)
    plan = df.attrs["subsample"]
    n_raw = sum(c for c, _ in plan.values())
    print(f"{dataset}: lấy mẫu {n_raw:,} → {len(df):,} flow "
          f"(lớp không quá {data.MIN_PER_CLASS:,} dòng được giữ hết)")
    width = max(map(len, plan))
    for name, (c, q) in sorted(plan.items(), key=lambda kv: -kv[1][0]):
        print(f"    {name:<{width}}  {c:>12,} → {q:>9,}  ({q / c:.1%})")
    print(f"  tỉ lệ trùng lặp trên toàn bộ file gốc, trước khi lấy mẫu: {dup_raw:.2%}")
    return df


def prepare(dataset: str, n: int | None) -> None:
    df, stats = data.clean(load(dataset, n))
    df = data.map_labels(df, dataset)
    path = data.save_processed(df, dataset)
    print(f"{dataset}: {len(df):,} dòng → {path}")
    print(f"  thống kê làm sạch: {stats}")
    if not n:
        counts = df[config.ATTACK_COL].value_counts()
        width = max(map(len, counts.index.astype(str)))
        print("  số flow theo tên tấn công:")
        for name, c in counts.items():
            print(f"    {name:<{width}}  {c:>12,}  ({c / len(df):.3%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*config.ALL_DATASETS, "all"], default="all")
    parser.add_argument("--subsample", type=int, metavar="N",
                        help="lấy mẫu phân tầng N flow thay vì giữ toàn bộ (máy ít RAM; bản trước C6 dùng "
                             "--dataset cic2018 --subsample 1000000)")
    args = parser.parse_args()
    for dataset in config.DATASETS if args.dataset == "all" else [args.dataset]:
        prepare(dataset, args.subsample or N_SUBSAMPLE[dataset])


if __name__ == "__main__":
    main()
