"""Tests for KS, PSI, categorical JS/TVD/chi2, missingness, BH, and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from driftquarry.config import Config, DriftConfig, LimitsConfig
from driftquarry.drift import (
    benjamini_hochberg,
    compute_categorical_drift,
    compute_numeric_drift,
    compute_psi,
    evaluate_all_features,
)
from driftquarry.pipeline import compare_dataframes
from tests.conftest import make_synthetic_frame


def test_benjamini_hochberg_matches_scipy() -> None:
    pvals = [0.001, 0.02, 0.04, 0.2, 0.5, 0.015, 0.8]
    adj, rej = benjamini_hochberg(pvals, alpha=0.05)
    expected = stats.false_discovery_control(pvals, method="bh")
    np.testing.assert_allclose(adj, expected, rtol=1e-12, atol=1e-12)
    assert rej == [bool(q <= 0.05) for q in expected]


def test_stable_distributions_produce_no_alert() -> None:
    base = make_synthetic_frame(seed=100, n=500)
    curr = make_synthetic_frame(seed=101, n=500)
    rep = compare_dataframes(base, curr, Config(seed=42))
    assert rep.data_drift_alert is False
    assert rep.missingness_alert is False
    assert rep.performance_alert is False
    assert rep.overall_status == "ok"


def test_known_injected_numeric_drift_detected() -> None:
    base = make_synthetic_frame(seed=10, n=500)
    curr = make_synthetic_frame(seed=11, n=500, x1_shift=1.2)
    rep = compare_dataframes(base, curr, Config(seed=42))
    assert rep.data_drift_alert is True
    x1 = next(f for f in rep.ranked_features if f.feature == "x1")
    assert x1.alert is True
    assert x1.status == "drift_detected"
    assert x1.numeric is not None
    assert x1.numeric.ks_statistic is not None and x1.numeric.ks_statistic > 0.35
    assert x1.numeric.psi.value is not None and x1.numeric.psi.tier == "major"
    assert x1.adj_p_value is not None and x1.adj_p_value < 0.01


def test_pvalue_alone_does_not_alert_for_tiny_shift() -> None:
    # Large N makes a tiny 0.07 SD shift statistically significant, yet below KS effect threshold
    rng = np.random.default_rng(7)
    base = pd.DataFrame({"x": rng.normal(0.0, 1.0, size=10_000)})
    curr = pd.DataFrame({"x": rng.normal(0.08, 1.0, size=10_000)})
    rep = compare_dataframes(base, curr, Config(seed=42))
    x = rep.ranked_features[0]
    assert x.raw_p_value is not None and x.raw_p_value < 0.01
    assert x.adj_p_value is not None and x.adj_p_value < 0.01
    assert x.primary_effect_size is not None and x.primary_effect_size < 0.15
    assert x.status == "significant_negligible_effect"
    assert x.alert is False
    assert rep.alert_triggered is False


def test_low_sample_constant_and_all_missing() -> None:
    base = pd.DataFrame(
        {
            "const_same": [5.0] * 50,
            "all_na": [np.nan] * 50,
            "few_obs": [1.0, 2.0, 3.0] + [np.nan] * 47,
            "cat_const": ["only"] * 50,
        }
    )
    curr = pd.DataFrame(
        {
            "const_same": [5.0] * 50,
            "all_na": [np.nan] * 50,
            "few_obs": [2.0, 3.0, 4.0] + [np.nan] * 47,
            "cat_const": ["only"] * 50,
        }
    )
    cfg = Config(limits=LimitsConfig(min_sample_size=20))
    rep = compare_dataframes(base, curr, cfg)
    by_name = {f.feature: f for f in rep.ranked_features}

    assert by_name["const_same"].status == "constant_stable"
    assert by_name["const_same"].numeric is not None
    assert by_name["const_same"].numeric.psi.status == "degenerate_bins"
    assert by_name["const_same"].alert is False

    assert by_name["all_na"].status == "all_missing"
    assert by_name["all_na"].alert is False

    assert by_name["few_obs"].status == "insufficient_sample"
    assert by_name["few_obs"].alert is False

    assert by_name["cat_const"].alert is False
    assert by_name["cat_const"].categorical is not None
    assert by_name["cat_const"].categorical.chi2_status == "skipped"


def test_psi_repeated_boundaries_and_infinities() -> None:
    rng = np.random.default_rng(123)
    # Heavily discrete column with repeated quantile boundaries
    base_s = pd.Series(rng.choice([0.0, 1.0, 2.0], size=200, p=[0.7, 0.2, 0.1]))
    curr_vals = rng.choice([0.0, 1.0, 2.0], size=200, p=[0.3, 0.3, 0.4])
    curr_s = pd.Series(curr_vals)
    curr_s.iloc[0] = np.inf
    curr_s.iloc[1] = -np.inf

    nres = compute_numeric_drift(base_s, curr_s, DriftConfig(psi_bins=10), min_sample_size=30)
    assert nres.n_current_inf == 2
    assert nres.psi.status == "ok"
    assert nres.psi.value is not None and np.isfinite(nres.psi.value)
    assert nres.psi.n_bins_used < 10

    # Constant PSI returns degenerate_bins
    const = np.ones(50)
    psi_const = compute_psi(const, const, DriftConfig(), min_sample_size=20)
    assert psi_const.status == "degenerate_bins"
    assert psi_const.value is None


def test_categorical_unseen_labels_and_missingness_shift() -> None:
    rng = np.random.default_rng(99)
    base_cat = pd.Series(rng.choice(["a", "b", "c"], size=300, p=[0.5, 0.3, 0.2]))
    curr_cat = pd.Series(rng.choice(["a", "b", "c", "unseen_x"], size=300, p=[0.2, 0.2, 0.2, 0.4]))
    cres = compute_categorical_drift(base_cat, curr_cat, DriftConfig(), min_sample_size=30)
    assert "unseen_x" in cres.unseen_categories
    assert cres.unseen_mass_current > 0.30
    assert cres.js_distance is not None and cres.js_distance > 0.30
    assert cres.total_variation is not None and cres.total_variation > 0.30

    # Sparse unseen category causes chi2 to be skipped honestly rather than invalid p-value
    base_sparse = pd.Series(["a"] * 100 + ["b"] * 100)
    curr_sparse = pd.Series(["a"] * 99 + ["b"] * 99 + ["rare1", "rare2"])
    c_sparse = compute_categorical_drift(base_sparse, curr_sparse, DriftConfig(), min_sample_size=30)
    assert c_sparse.chi2_status == "skipped"
    assert "assumptions" in c_sparse.chi2_reason.lower()

    # Dedicated missingness shift signal
    base_df = pd.DataFrame({"f": [1.0] * 196 + [np.nan] * 4})
    curr_df = pd.DataFrame({"f": [1.0] * 140 + [np.nan] * 60})
    reps, _ = evaluate_all_features(base_df, curr_df, ["f"], {"f": "numeric"}, Config())
    assert reps[0].missingness.alert is True
    assert reps[0].missingness.delta > 0.25
    assert reps[0].missingness.adj_p_value is not None and reps[0].missingness.adj_p_value < 0.01
