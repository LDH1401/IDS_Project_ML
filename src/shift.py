"""Phân tích dịch chuyển phân phối giữa hai mạng (UNSW và CIC-2018).  Phụ trách: B (B10)

Dùng để giải thích vì sao mô hình sụp ở kịch bản S4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config, preprocessing

_ADV_MAX_PER_DOMAIN = 50_000


def _common_feature_columns(X_a: pd.DataFrame, X_b: pd.DataFrame) -> list[str]:
    """Lấy danh sách cột đặc trưng số chung giữa X_a và X_b theo đúng thứ tự của X_a."""
    if len(X_a) == 0 or len(X_b) == 0:
        raise ValueError("X_a và X_b đều phải khác rỗng")
    cols_a = preprocessing.feature_columns(X_a)
    cols_b = set(preprocessing.feature_columns(X_b))
    common = [c for c in cols_a if c in cols_b]
    if not common:
        raise ValueError("Không có cột đặc trưng chung nào giữa X_a và X_b")
    return common


def _prepare_numeric_array(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Ép kiểu float64, xử lý NaN/Inf và chặn ngưỡng float32 để mô hình cây không bị tràn."""
    arr = df[cols].to_numpy(dtype=np.float64, copy=True)
    arr = np.nan_to_num(
        arr,
        nan=0.0,
        posinf=preprocessing.FLOAT32_MAX,
        neginf=-preprocessing.FLOAT32_MAX,
    )
    return np.clip(arr, -preprocessing.FLOAT32_MAX, preprocessing.FLOAT32_MAX)


def _sample_domain(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=seed)


def adversarial_validation(X_a: pd.DataFrame, X_b: pd.DataFrame,
                           seed: int = config.RANDOM_STATE) -> tuple[float, pd.Series]:
    """Train một bộ phân loại để phân biệt flow của bộ A với flow của bộ B (nên chỉ dùng Benign).  (B10)

    Trả về (AUC qua cross-validation, độ quan trọng của đặc trưng sắp giảm dần).
    AUC gần 1 → hai mạng khác biệt lớn; các đặc trưng quan trọng nhất là đặc trưng gây dịch chuyển.
    """
    cols = _common_feature_columns(X_a, X_b)
    df_a = _sample_domain(X_a, _ADV_MAX_PER_DOMAIN, seed)
    df_b = _sample_domain(X_b, _ADV_MAX_PER_DOMAIN, seed)

    min_class = min(len(df_a), len(df_b))
    if min_class < 5:
        raise ValueError(f"Mỗi miền cần ít nhất 5 mẫu để chạy 5-fold CV, nhận được {min_class}")

    X = np.vstack([_prepare_numeric_array(df_a, cols), _prepare_numeric_array(df_b, cols)])
    y = np.concatenate([np.zeros(len(df_a), dtype=int), np.ones(len(df_b), dtype=int)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs: list[float] = []
    importances = np.zeros(len(cols), dtype=np.float64)

    for train_idx, val_idx in cv.split(X, y):
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(X[train_idx], y[train_idx])
        prob = clf.predict_proba(X[val_idx])[:, 1]
        aucs.append(float(roc_auc_score(y[val_idx], prob)))
        importances += clf.feature_importances_

    mean_auc = float(np.mean(aucs))
    imp_series = pd.Series(importances / cv.n_splits, index=cols, name="importance")
    imp_series = imp_series.sort_values(ascending=False)
    return mean_auc, imp_series


def ks_table(X_a: pd.DataFrame, X_b: pd.DataFrame) -> pd.DataFrame:
    """Kiểm định Kolmogorov–Smirnov cho từng cột chung: feature, statistic, pvalue, sắp giảm theo statistic.  (B10)"""
    cols = _common_feature_columns(X_a, X_b)
    rows: list[dict[str, object]] = []
    for col in cols:
        a_vals = np.asarray(X_a[col], dtype=np.float64)
        b_vals = np.asarray(X_b[col], dtype=np.float64)
        a_vals = a_vals[np.isfinite(a_vals)]
        b_vals = b_vals[np.isfinite(b_vals)]
        if len(a_vals) == 0 or len(b_vals) == 0:
            raise ValueError(f"Cột {col!r} không có giá trị hữu hạn để chạy KS test")
        res = ks_2samp(a_vals, b_vals)
        rows.append({
            "feature": col,
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["statistic", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
