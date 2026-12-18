"""Kiểm thử cho module src/shift.py (B10: adversarial validation & KS test)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import shift


def test_same_distribution_has_low_auc_and_small_ks():
    rng = np.random.default_rng(42)
    X_a = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, 300),
        "f2": rng.normal(5.0, 2.0, 300),
        "f3": rng.integers(0, 10, 300),
        "row_id": np.arange(300),
    })
    X_b = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, 300),
        "f2": rng.normal(5.0, 2.0, 300),
        "f3": rng.integers(0, 10, 300),
        "row_id": np.arange(300, 600),
    })

    auc, imp = shift.adversarial_validation(X_a, X_b, seed=42)
    ks = shift.ks_table(X_a, X_b)

    assert 0.35 <= auc <= 0.65
    assert list(imp.index) and "row_id" not in imp.index
    assert np.isclose(imp.sum(), 1.0, atol=1e-6)
    assert set(ks.columns) >= {"feature", "statistic", "pvalue"}
    assert ks["statistic"].max() < 0.15


def test_shifted_distribution_detects_top_feature():
    rng = np.random.default_rng(7)
    X_a = pd.DataFrame({
        "stable": rng.normal(0.0, 1.0, 250),
        "shifted": rng.normal(0.0, 1.0, 250),
    })
    X_b = pd.DataFrame({
        "stable": rng.normal(0.0, 1.0, 250),
        "shifted": rng.normal(10.0, 1.0, 250),
    })

    auc, imp = shift.adversarial_validation(X_a, X_b, seed=7)
    ks = shift.ks_table(X_a, X_b)

    assert auc > 0.95
    assert imp.index[0] == "shifted"
    assert ks.iloc[0]["feature"] == "shifted"
    assert ks.iloc[0]["statistic"] > 0.9
    assert ks.iloc[0]["pvalue"] < 1e-10


def test_extreme_values_and_invalid_inputs():
    rng = np.random.default_rng(1)
    X_a = pd.DataFrame({
        "f1": np.r_[rng.normal(0.0, 1.0, 48), [1e305, np.nan]],
        "f2": rng.normal(0.0, 1.0, 50),
    })
    X_b = pd.DataFrame({
        "f1": np.r_[rng.normal(0.0, 1.0, 48), [-1e305, np.inf]],
        "f2": rng.normal(8.0, 1.0, 50),
    })

    auc, imp = shift.adversarial_validation(X_a, X_b, seed=1)
    ks = shift.ks_table(X_a, X_b)
    assert 0.0 <= auc <= 1.0
    assert len(imp) == 2
    assert len(ks) == 2

    with pytest.raises(ValueError):
        shift.adversarial_validation(X_a.iloc[:0], X_b)
    with pytest.raises(ValueError):
        shift.ks_table(X_a[["f1"]], X_b[["f2"]])
