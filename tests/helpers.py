"""Hàm dùng chung cho các test: dữ liệu giả dạng NetFlow và cơ chế bỏ qua test của hàm chưa cài đặt."""
import functools

import numpy as np
import pandas as pd
import pytest

FAMILIES = np.array(["benign", "dos", "recon", "exploit-web"])
ATTACK_NAME = {"benign": "Benign", "dos": "DoS", "recon": "Reconnaissance", "exploit-web": "Exploits"}


def needs_impl(test):
    """Bỏ qua test nếu hàm được kiểm tra còn báo NotImplementedError; test tự chạy khi hàm được cài đặt."""
    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        try:
            return test(*args, **kwargs)
        except NotImplementedError as exc:
            pytest.skip(f"chưa cài đặt ({exc})")
    return wrapper


def make_flows(n: int = 600, seed: int = 0, n_duplicates: int = 60) -> pd.DataFrame:
    """Dữ liệu giả có cùng tên cột với NetFlow v2 (rút gọn), kèm n_duplicates bản trùng lặp hoàn toàn."""
    rng = np.random.default_rng(seed)
    fam = rng.choice(FAMILIES, size=n, p=[0.7, 0.1, 0.1, 0.1])
    df = pd.DataFrame({
        "IPV4_SRC_ADDR": [f"10.0.{i % 250}.{i % 200}" for i in range(n)],
        "IPV4_DST_ADDR": "149.171.126.3",
        "L4_SRC_PORT": rng.integers(1024, 65535, n),
        "L4_DST_PORT": rng.choice([22, 53, 80, 443], n),
        "PROTOCOL": rng.choice([6, 17], n),
        "L7_PROTO": rng.choice([5.0, 7.0, 91.0], n),
        "IN_BYTES": rng.integers(40, 5000, n),
        "OUT_BYTES": rng.integers(0, 20000, n),
        "IN_PKTS": rng.integers(1, 50, n),
        "OUT_PKTS": rng.integers(0, 50, n),
        "FLOW_DURATION_MILLISECONDS": rng.integers(0, 10000, n),
        "DURATION_IN": rng.integers(0, 5000, n),
        "DURATION_OUT": rng.integers(0, 5000, n),
        "MIN_TTL": rng.choice([31, 62, 254], n),
        "MAX_TTL": rng.choice([31, 62, 254], n),
        "TCP_FLAGS": rng.choice([2, 22, 27], n),
        "CLIENT_TCP_FLAGS": rng.choice([2, 27], n),
        "SERVER_TCP_FLAGS": rng.choice([0, 20, 27], n),
        "Attack": [ATTACK_NAME[f] for f in fam],
        "label_bin": (fam != "benign").astype(int),
        "label_family": fam,
    })
    seconds = np.maximum(df["FLOW_DURATION_MILLISECONDS"] / 1000, 1e-3)
    df["SRC_TO_DST_AVG_THROUGHPUT"] = df["IN_BYTES"] * 8 / seconds
    df["SRC_TO_DST_SECOND_BYTES"] = df["IN_BYTES"] / seconds
    if n_duplicates:
        dup = df.sample(min(n_duplicates, n), random_state=seed)
        df = pd.concat([df, dup], ignore_index=True)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def content_columns(df: pd.DataFrame) -> list[str]:
    """Mọi cột trừ row_id: hai dòng giống nhau ở các cột này là bản trùng lặp."""
    return [c for c in df.columns if c != "row_id"]
