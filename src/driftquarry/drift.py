"""Statistical drift estimators, missingness shift, and BH FDR correction."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from driftquarry.config import Config, DriftConfig
from driftquarry.models import (
    BHSummary,
    CategoricalDriftResult,
    CategoryDistribution,
    FeatureDriftReport,
    MissingnessResult,
    NumericDriftResult,
    NumericHistogram,
    PSIBin,
    PSIResult,
)

PSI_LIMITATIONS = [
    "PSI depends on quantile bin count and bin edges; repeated values reduce effective bins.",
    "PSI is insensitive to within-bin shifts and ignores multivariate dependencies.",
    "Laplace smoothing prevents log(0) infinities but can slightly dampen extreme small-sample bins.",
]

KS_LIMITATIONS = [
    "KS tests marginal distributions only; p-values shrink with large N even for tiny shifts.",
    "Interpret KS statistic D (effect size) alongside BH-adjusted p-values, never p-value alone.",
    "Marginal drift tests cannot detect multivariate correlation shifts or label-mapping changes.",
]

CATEGORICAL_LIMITATIONS = [
    "Missing values are excluded from category proportions and monitored separately.",
    "Chi-square is skipped when expected cell counts fail validity assumptions.",
    "Jensen-Shannon distance (base 2, [0, 1]) handles unseen categories smoothly.",
]


def benjamini_hochberg(p_values: list[float], alpha: float) -> tuple[list[float], list[bool]]:
    """Compute Benjamini-Hochberg adjusted p-values and rejection indicators."""
    m = len(p_values)
    if m == 0:
        return [], []
    arr = np.asarray(p_values, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("All p-values passed to benjamini_hochberg must be finite in [0, 1].")

    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    ranks = np.arange(1, m + 1, dtype=float)
    adj_ranked = ranked * (float(m) / ranks)
    # Enforce non-decreasing monotonicity from largest to smallest
    adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)

    adj = np.empty(m, dtype=float)
    adj[order] = adj_ranked
    rejected = [bool(q <= alpha) for q in adj]
    return [float(q) for q in adj], rejected


def compute_missingness_shift(
    baseline_s: pd.Series,
    current_s: pd.Series,
    column: str,
    cfg: DriftConfig,
    min_sample_size: int,
) -> MissingnessResult:
    """Measure missing-rate shift as a separate monitoring signal."""
    n_b = int(len(baseline_s))
    n_c = int(len(current_s))
    miss_b = int(baseline_s.isna().sum())
    miss_c = int(current_s.isna().sum())
    rate_b = miss_b / n_b if n_b > 0 else 0.0
    rate_c = miss_c / n_c if n_c > 0 else 0.0
    delta = rate_c - rate_b
    abs_delta = abs(delta)

    if n_b < min_sample_size or n_c < min_sample_size:
        return MissingnessResult(
            column=column,
            n_baseline_total=n_b,
            n_current_total=n_c,
            n_baseline_missing=miss_b,
            n_current_missing=miss_c,
            rate_baseline=rate_b,
            rate_current=rate_c,
            delta=delta,
            abs_delta=abs_delta,
            test_method="insufficient_sample",
            raw_p_value=None,
            status="insufficient_sample",
            alert=False,
            reason=f"Insufficient sample size (baseline={n_b}, current={n_c}, min={min_sample_size}).",
        )

    obs_b = n_b - miss_b
    obs_c = n_c - miss_c
    if (miss_b == 0 and miss_c == 0) or (obs_b == 0 and obs_c == 0):
        return MissingnessResult(
            column=column,
            n_baseline_total=n_b,
            n_current_total=n_c,
            n_baseline_missing=miss_b,
            n_current_missing=miss_c,
            rate_baseline=rate_b,
            rate_current=rate_c,
            delta=delta,
            abs_delta=abs_delta,
            test_method="none_zero_variance",
            raw_p_value=1.0,
            status="stable",
            alert=False,
            reason="Identical constant missingness in both windows (0% or 100%).",
        )

    table = np.array([[miss_b, obs_b], [miss_c, obs_c]], dtype=float)
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / float(n_b + n_c)

    if float(expected.min()) >= 5.0:
        pooled = (miss_b + miss_c) / float(n_b + n_c)
        se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_b + 1.0 / n_c))
        if se == 0.0:
            raw_p = 1.0
        else:
            z = (rate_c - rate_b) / se
            raw_p = float(2.0 * stats.norm.sf(abs(z)))
        method = "two_prop_z"
    else:
        _, p_val = stats.fisher_exact(table.astype(int), alternative="two-sided")
        raw_p = float(p_val)
        method = "fisher_exact"

    raw_p = float(np.clip(raw_p, 0.0, 1.0))
    return MissingnessResult(
        column=column,
        n_baseline_total=n_b,
        n_current_total=n_c,
        n_baseline_missing=miss_b,
        n_current_missing=miss_c,
        rate_baseline=rate_b,
        rate_current=rate_c,
        delta=delta,
        abs_delta=abs_delta,
        test_method=method,
        raw_p_value=raw_p,
        status="pending_bh",
        alert=False,
        reason="",
    )


def compute_psi(
    base_finite: np.ndarray,
    curr_finite: np.ndarray,
    cfg: DriftConfig,
    min_sample_size: int,
) -> PSIResult:
    """Compute Population Stability Index using robust deduplicated reference quantile bins."""
    if base_finite.size == 0 or curr_finite.size == 0:
        return PSIResult(
            value=None,
            tier="undefined",
            status="all_missing",
            reason="No finite observations in baseline or current window.",
            epsilon=cfg.psi_epsilon,
            limitations=list(PSI_LIMITATIONS),
        )
    if base_finite.size < min_sample_size or curr_finite.size < min_sample_size:
        return PSIResult(
            value=None,
            tier="undefined",
            status="insufficient_sample",
            reason=(
                f"Insufficient finite samples for PSI "
                f"(baseline={base_finite.size}, current={curr_finite.size}, min={min_sample_size})."
            ),
            epsilon=cfg.psi_epsilon,
            limitations=list(PSI_LIMITATIONS),
        )

    quantiles = np.linspace(0.0, 1.0, cfg.psi_bins + 1)
    raw_edges = np.quantile(base_finite, quantiles)
    unique_edges = np.unique(raw_edges)

    if unique_edges.size < 2:
        return PSIResult(
            value=None,
            tier="undefined",
            status="degenerate_bins",
            reason="Reference column is constant; quantile bins collapse to a single boundary.",
            epsilon=cfg.psi_epsilon,
            limitations=list(PSI_LIMITATIONS),
        )

    # Interior edges partition (-inf, e1], (e1, e2], ..., (ek-1, +inf)
    interior = unique_edges[1:-1]
    n_bins = int(interior.size + 1)
    b_idx = np.searchsorted(interior, base_finite, side="right")
    c_idx = np.searchsorted(interior, curr_finite, side="right")
    b_counts = np.bincount(b_idx, minlength=n_bins)
    c_counts = np.bincount(c_idx, minlength=n_bins)

    eps = cfg.psi_epsilon
    b_props = (b_counts.astype(float) / float(base_finite.size) + eps) / (1.0 + n_bins * eps)
    c_props = (c_counts.astype(float) / float(curr_finite.size) + eps) / (1.0 + n_bins * eps)

    contributions = (c_props - b_props) * np.log(c_props / b_props)
    psi_val = float(max(0.0, float(np.sum(contributions))))

    if psi_val >= cfg.psi_threshold:
        tier = "major"
    elif psi_val >= cfg.psi_moderate:
        tier = "moderate"
    else:
        tier = "stable"

    psi_bins: list[PSIBin] = []
    full_edges: list[float | None] = [None] + [float(e) for e in interior] + [None]
    for i in range(n_bins):
        psi_bins.append(
            PSIBin(
                lower=full_edges[i],
                upper=full_edges[i + 1],
                baseline_prop=float(b_props[i]),
                current_prop=float(c_props[i]),
                baseline_count=int(b_counts[i]),
                current_count=int(c_counts[i]),
                contribution=float(contributions[i]),
            )
        )

    note = (
        f"Reduced to {n_bins} bins from requested {cfg.psi_bins} due to repeated quantile boundaries."
        if n_bins < cfg.psi_bins
        else f"Computed with {n_bins} reference quantile bins."
    )
    return PSIResult(
        value=psi_val,
        tier=tier,
        status="ok",
        reason=note,
        bins=psi_bins,
        n_bins_used=n_bins,
        epsilon=eps,
        limitations=list(PSI_LIMITATIONS),
    )


def _build_histogram(
    base_finite: np.ndarray,
    curr_finite: np.ndarray,
    n_bins: int,
) -> NumericHistogram | None:
    if base_finite.size == 0 and curr_finite.size == 0:
        return None
    combined = np.concatenate([base_finite, curr_finite])
    lo = float(np.min(combined))
    hi = float(np.max(combined))
    if not math.isfinite(lo) or not math.isfinite(hi):
        return None
    if hi <= lo:
        edges = np.array([lo - 0.5, hi + 0.5], dtype=float)
    else:
        edges = np.linspace(lo, hi, n_bins + 1, dtype=float)
    b_counts, _ = np.histogram(base_finite, bins=edges)
    c_counts, _ = np.histogram(curr_finite, bins=edges)
    b_tot = float(max(1, base_finite.size))
    c_tot = float(max(1, curr_finite.size))
    return NumericHistogram(
        bin_edges=[float(x) for x in edges],
        baseline_counts=[int(x) for x in b_counts],
        current_counts=[int(x) for x in c_counts],
        baseline_density=[float(x / b_tot) for x in b_counts],
        current_density=[float(x / c_tot) for x in c_counts],
    )


def compute_numeric_drift(
    baseline_s: pd.Series,
    current_s: pd.Series,
    cfg: DriftConfig,
    min_sample_size: int,
) -> NumericDriftResult:
    """Compute KS statistic/p-value, PSI, summaries, and histogram for a numeric feature."""
    b_arr = baseline_s.to_numpy(dtype=float, na_value=np.nan)
    c_arr = current_s.to_numpy(dtype=float, na_value=np.nan)
    b_inf = int(np.isinf(b_arr).sum())
    c_inf = int(np.isinf(c_arr).sum())
    b_fin = b_arr[np.isfinite(b_arr)]
    c_fin = c_arr[np.isfinite(c_arr)]

    def _stats_summary(arr: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
        if arr.size == 0:
            return None, None, None, None
        q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
        return (
            float(np.mean(arr)),
            float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            float(med),
            float(q75 - q25),
        )

    b_mean, b_std, b_med, b_iqr = _stats_summary(b_fin)
    c_mean, c_std, c_med, c_iqr = _stats_summary(c_fin)

    psi_res = compute_psi(b_fin, c_fin, cfg, min_sample_size)
    hist = _build_histogram(b_fin, c_fin, cfg.histogram_bins)

    if b_fin.size == 0 or c_fin.size == 0:
        ks_stat: float | None = None
        ks_p: float | None = None
        ks_status = "all_missing"
        ks_reason = "No finite observations in baseline or current window."
    elif b_fin.size < min_sample_size or c_fin.size < min_sample_size:
        ks_stat = None
        ks_p = None
        ks_status = "insufficient_sample"
        ks_reason = (
            f"Insufficient finite samples for KS test "
            f"(baseline={b_fin.size}, current={c_fin.size}, min={min_sample_size})."
        )
    elif np.unique(b_fin).size == 1 and np.unique(c_fin).size == 1 and b_fin[0] == c_fin[0]:
        ks_stat = 0.0
        ks_p = 1.0
        ks_status = "constant_equal"
        ks_reason = "Column is constant with the exact same value in both windows."
    else:
        res = stats.ks_2samp(b_fin, c_fin, alternative="two-sided", method="auto")
        ks_stat = float(res.statistic)
        ks_p = float(np.clip(res.pvalue, 0.0, 1.0))
        ks_status = "ok"
        ks_reason = "Two-sample Kolmogorov-Smirnov test computed on finite values."

    lims = list(KS_LIMITATIONS)
    if b_inf > 0 or c_inf > 0:
        lims.append(
            f"Excluded non-finite values from KS/PSI/histogram (baseline={b_inf}, current={c_inf})."
        )

    return NumericDriftResult(
        n_baseline_valid=int(b_fin.size),
        n_current_valid=int(c_fin.size),
        n_baseline_inf=b_inf,
        n_current_inf=c_inf,
        baseline_mean=b_mean,
        current_mean=c_mean,
        baseline_std=b_std,
        current_std=c_std,
        baseline_median=b_med,
        current_median=c_med,
        baseline_iqr=b_iqr,
        current_iqr=c_iqr,
        ks_statistic=ks_stat,
        ks_p_value=ks_p,
        ks_status=ks_status,
        ks_reason=ks_reason,
        psi=psi_res,
        histogram=hist,
        limitations=lims,
    )


def compute_categorical_drift(
    baseline_s: pd.Series,
    current_s: pd.Series,
    cfg: DriftConfig,
    min_sample_size: int,
) -> CategoricalDriftResult:
    """Compute JS distance, TVD, unseen tracking, and assumption-checked chi-square."""
    b_obs = baseline_s.dropna().astype(str)
    c_obs = current_s.dropna().astype(str)
    n_b = int(len(b_obs))
    n_c = int(len(c_obs))

    b_counts_map = b_obs.value_counts().to_dict()
    c_counts_map = c_obs.value_counts().to_dict()
    b_cats = set(b_counts_map.keys())
    c_cats = set(c_counts_map.keys())
    all_cats = sorted(b_cats | c_cats)

    unseen = sorted(c_cats - b_cats)
    disappeared = sorted(b_cats - c_cats)
    unseen_count = int(sum(c_counts_map[k] for k in unseen))
    unseen_mass = float(unseen_count / n_c) if n_c > 0 else 0.0

    if n_b == 0 or n_c == 0:
        return CategoricalDriftResult(
            n_baseline_valid=n_b,
            n_current_valid=n_c,
            n_unique_baseline=len(b_cats),
            n_unique_current=len(c_cats),
            unseen_categories=unseen[:25],
            unseen_count_current=unseen_count,
            unseen_mass_current=unseen_mass,
            disappeared_categories=disappeared[:25],
            js_distance=None,
            total_variation=None,
            chi2_statistic=None,
            chi2_p_value=None,
            chi2_dof=None,
            chi2_status="skipped",
            chi2_reason="No observed non-missing categories in baseline or current window.",
            distribution=None,
            limitations=list(CATEGORICAL_LIMITATIONS),
        )

    b_vec = np.array([b_counts_map.get(cat, 0) for cat in all_cats], dtype=float)
    c_vec = np.array([c_counts_map.get(cat, 0) for cat in all_cats], dtype=float)
    p = b_vec / float(n_b)
    q = c_vec / float(n_c)

    js_val = float(np.clip(jensenshannon(p, q, base=2.0), 0.0, 1.0))
    tvd_val = float(np.clip(0.5 * float(np.sum(np.abs(p - q))), 0.0, 1.0))

    # Build top-K chart distribution (largest combined shift or frequency)
    diffs = np.abs(q - p) + 0.01 * (p + q)
    top_order = np.argsort(-diffs, kind="mergesort")
    if len(all_cats) <= cfg.top_categories:
        chart_cats = [all_cats[i] for i in top_order]
        chart_bp = [float(p[i]) for i in top_order]
        chart_cp = [float(q[i]) for i in top_order]
        chart_bc = [int(b_vec[i]) for i in top_order]
        chart_cc = [int(c_vec[i]) for i in top_order]
        grouped = 0
    else:
        keep = top_order[: cfg.top_categories - 1]
        rest = top_order[cfg.top_categories - 1 :]
        chart_cats = [all_cats[i] for i in keep] + ["(other)"]
        chart_bp = [float(p[i]) for i in keep] + [float(np.sum(p[rest]))]
        chart_cp = [float(q[i]) for i in keep] + [float(np.sum(q[rest]))]
        chart_bc = [int(b_vec[i]) for i in keep] + [int(np.sum(b_vec[rest]))]
        chart_cc = [int(c_vec[i]) for i in keep] + [int(np.sum(c_vec[rest]))]
        grouped = int(len(rest))

    dist = CategoryDistribution(
        categories=chart_cats,
        baseline_props=chart_bp,
        current_props=chart_cp,
        baseline_counts=chart_bc,
        current_counts=chart_cc,
        grouped_other_count=grouped,
    )

    # Calibrated chi-square validity checks
    chi2_stat: float | None = None
    chi2_p: float | None = None
    chi2_dof: int | None = None
    if n_b < min_sample_size or n_c < min_sample_size:
        chi2_status = "skipped"
        chi2_reason = (
            f"Insufficient observed sample size "
            f"(baseline={n_b}, current={n_c}, min={min_sample_size})."
        )
    elif len(all_cats) < 2:
        chi2_status = "skipped"
        chi2_reason = "Fewer than 2 distinct observed categories across windows."
    else:
        contingency = np.vstack([b_vec, c_vec])
        col_totals = contingency.sum(axis=0)
        valid_cols = col_totals > 0
        contingency = contingency[:, valid_cols]
        if contingency.shape[1] < 2:
            chi2_status = "skipped"
            chi2_reason = "Fewer than 2 non-empty categories for contingency table."
        else:
            row_totals = contingency.sum(axis=1, keepdims=True)
            col_totals = contingency.sum(axis=0, keepdims=True)
            expected = (row_totals @ col_totals) / float(contingency.sum())
            min_exp = float(expected.min())
            frac_ok = float(np.mean(expected >= cfg.chi2_min_expected))
            if min_exp < 1.0 or frac_ok < cfg.chi2_min_expected_fraction:
                chi2_status = "skipped"
                chi2_reason = (
                    f"Chi-square assumptions not met (min expected={min_exp:.2f}, "
                    f"fraction>={cfg.chi2_min_expected:.1f}={frac_ok:.2%}); "
                    "relying on bounded JS distance and TVD."
                )
            else:
                stat, p_val, dof, _ = stats.chi2_contingency(contingency, correction=False)
                chi2_stat = float(stat)
                chi2_p = float(np.clip(p_val, 0.0, 1.0))
                chi2_dof = int(dof)
                chi2_status = "ok"
                chi2_reason = "Chi-square test of homogeneity assumptions satisfied."

    return CategoricalDriftResult(
        n_baseline_valid=n_b,
        n_current_valid=n_c,
        n_unique_baseline=len(b_cats),
        n_unique_current=len(c_cats),
        unseen_categories=unseen[:25],
        unseen_count_current=unseen_count,
        unseen_mass_current=unseen_mass,
        disappeared_categories=disappeared[:25],
        js_distance=js_val,
        total_variation=tvd_val,
        chi2_statistic=chi2_stat,
        chi2_p_value=chi2_p,
        chi2_dof=chi2_dof,
        chi2_status=chi2_status,
        chi2_reason=chi2_reason,
        distribution=dist,
        limitations=list(CATEGORICAL_LIMITATIONS),
    )


def evaluate_all_features(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
    feature_types: dict[str, str],
    config: Config,
) -> tuple[list[FeatureDriftReport], BHSummary]:
    """Run drift + missingness estimators for all features with global BH FDR correction."""
    cfg = config.drift
    min_n = config.limits.min_sample_size

    raw_numeric: dict[str, NumericDriftResult] = {}
    raw_categorical: dict[str, CategoricalDriftResult] = {}
    raw_missing: dict[str, MissingnessResult] = {}

    # Collect valid p-values for global BH correction
    # Each entry: (test_id, kind, feature, p_value)
    bh_tests: list[tuple[str, str, str, float]] = []

    for col in feature_columns:
        bs = baseline_df[col]
        cs = current_df[col]
        ftype = feature_types[col]

        miss = compute_missingness_shift(bs, cs, col, cfg, min_n)
        raw_missing[col] = miss
        if miss.raw_p_value is not None and miss.test_method in {"two_prop_z", "fisher_exact"}:
            bh_tests.append((f"missingness:{col}", "missingness", col, miss.raw_p_value))

        if ftype == "numeric":
            nres = compute_numeric_drift(bs, cs, cfg, min_n)
            raw_numeric[col] = nres
            if nres.ks_status == "ok" and nres.ks_p_value is not None:
                bh_tests.append((f"ks:{col}", "feature", col, nres.ks_p_value))
        else:
            cres = compute_categorical_drift(bs, cs, cfg, min_n)
            raw_categorical[col] = cres
            if cres.chi2_status == "ok" and cres.chi2_p_value is not None:
                bh_tests.append((f"chi2:{col}", "feature", col, cres.chi2_p_value))

    adj_ps, rejects = benjamini_hochberg([t[3] for t in bh_tests], cfg.alpha)
    bh_lookup: dict[tuple[str, str], tuple[float, bool]] = {}
    for (_tid, kind, col, _), q, rej in zip(bh_tests, adj_ps, rejects, strict=True):
        bh_lookup[(kind, col)] = (q, rej)

    bh_summary = BHSummary(
        alpha=cfg.alpha,
        family_definition=(
            "Global Benjamini-Hochberg FDR across all valid numeric KS, categorical chi-square, "
            "and missingness shift hypothesis tests in this comparison."
        ),
        n_tests_included=len(bh_tests),
        n_rejected=sum(1 for r in rejects if r),
        included_test_ids=[t[0] for t in bh_tests],
    )

    reports: list[FeatureDriftReport] = []
    for col in feature_columns:
        ftype = feature_types[col]
        m = raw_missing[col]
        m_bh = bh_lookup.get(("missingness", col))
        if m_bh is not None:
            m_adj, m_rej = m_bh
            m_effect = m.abs_delta >= cfg.missingness_threshold
            if m_effect and m_rej:
                m_status = "missingness_shift_detected"
                m_alert = True
                m_reason = (
                    f"Missing rate shifted by {m.delta:+.1%} "
                    f"(|delta|={m.abs_delta:.1%} >= {cfg.missingness_threshold:.1%}) "
                    f"and BH adj p={m_adj:.4g} <= {cfg.alpha}."
                )
            elif m_effect and not m_rej:
                m_status = "effect_only_not_significant"
                m_alert = False
                m_reason = (
                    f"Missing rate shifted by {m.delta:+.1%} (>= {cfg.missingness_threshold:.1%}), "
                    f"but BH adj p={m_adj:.4g} > {cfg.alpha} (uncertain)."
                )
            elif not m_effect and m_rej:
                m_status = "significant_negligible_effect"
                m_alert = False
                m_reason = (
                    f"BH adj p={m_adj:.4g} <= {cfg.alpha}, but |delta|={m.abs_delta:.1%} "
                    f"< threshold {cfg.missingness_threshold:.1%} (no alert)."
                )
            else:
                m_status = "stable"
                m_alert = False
                m_reason = (
                    f"No material missingness shift (delta={m.delta:+.1%}, adj p={m_adj:.4g})."
                )
            miss_final = MissingnessResult(
                column=m.column,
                n_baseline_total=m.n_baseline_total,
                n_current_total=m.n_current_total,
                n_baseline_missing=m.n_baseline_missing,
                n_current_missing=m.n_current_missing,
                rate_baseline=m.rate_baseline,
                rate_current=m.rate_current,
                delta=m.delta,
                abs_delta=m.abs_delta,
                test_method=m.test_method,
                raw_p_value=m.raw_p_value,
                adj_p_value=m_adj,
                bh_rejected=m_rej,
                status=m_status,
                alert=m_alert,
                reason=m_reason,
            )
        else:
            miss_final = m

        warnings: list[str] = []
        f_bh = bh_lookup.get(("feature", col))

        if ftype == "numeric":
            nres = raw_numeric[col]
            primary_metric = "ks_statistic"
            effect = nres.ks_statistic
            raw_p = nres.ks_p_value
            sample_b = nres.n_baseline_valid
            sample_c = nres.n_current_valid
            lims = list(nres.limitations)

            if nres.n_baseline_inf > 0 or nres.n_current_inf > 0:
                warnings.append(
                    f"Non-finite values excluded (base={nres.n_baseline_inf}, "
                    f"curr={nres.n_current_inf})."
                )
            if nres.psi.status == "degenerate_bins":
                warnings.append("PSI undefined: reference column has degenerate/constant bins.")
            elif nres.psi.value is not None and nres.psi.n_bins_used < cfg.psi_bins:
                warnings.append(
                    f"PSI used {nres.psi.n_bins_used}/{cfg.psi_bins} bins due to repeated edges."
                )

            if nres.ks_status in {"all_missing", "insufficient_sample"}:
                status = nres.ks_status
                alert = False
                alert_reason = nres.ks_reason
                adj_p: float | None = None
                bh_inc = False
                bh_rej: bool | None = None
            elif nres.ks_status == "constant_equal":
                status = "constant_stable"
                alert = False
                alert_reason = nres.ks_reason
                adj_p = None
                bh_inc = False
                bh_rej = None
            else:
                assert effect is not None and f_bh is not None
                adj_p, bh_rej = f_bh
                bh_inc = True
                effect_ok = effect >= cfg.ks_threshold
                if effect_ok and bh_rej:
                    status = "drift_detected"
                    alert = True
                    psi_note = (
                        f"; PSI={nres.psi.value:.3f} ({nres.psi.tier})"
                        if nres.psi.value is not None
                        else ""
                    )
                    alert_reason = (
                        f"KS={effect:.3f} >= {cfg.ks_threshold:.2f} and "
                        f"BH adj p={adj_p:.4g} <= {cfg.alpha}{psi_note}."
                    )
                elif effect_ok and not bh_rej:
                    status = "effect_only_not_significant"
                    alert = False
                    alert_reason = (
                        f"KS={effect:.3f} >= {cfg.ks_threshold:.2f}, "
                        f"but BH adj p={adj_p:.4g} > {cfg.alpha} (insufficient statistical evidence)."
                    )
                elif not effect_ok and bh_rej:
                    status = "significant_negligible_effect"
                    alert = False
                    alert_reason = (
                        f"BH adj p={adj_p:.4g} <= {cfg.alpha}, but KS={effect:.3f} < "
                        f"effect threshold {cfg.ks_threshold:.2f} (p-value alone does not alert)."
                    )
                else:
                    status = "stable"
                    alert = False
                    alert_reason = (
                        f"KS={effect:.3f} < {cfg.ks_threshold:.2f}, BH adj p={adj_p:.4g}."
                    )

            reports.append(
                FeatureDriftReport(
                    rank=0,
                    feature=col,
                    feature_type="numeric",
                    primary_metric=primary_metric,
                    primary_effect_size=effect,
                    raw_p_value=raw_p,
                    adj_p_value=adj_p,
                    bh_included=bh_inc,
                    bh_rejected=bh_rej,
                    sample_size_baseline=sample_b,
                    sample_size_current=sample_c,
                    status=status,
                    alert=alert,
                    alert_reason=alert_reason,
                    missingness=miss_final,
                    numeric=nres,
                    categorical=None,
                    warnings=warnings,
                    limitations=lims,
                )
            )
        else:
            cres = raw_categorical[col]
            primary_metric = "js_distance"
            effect = cres.js_distance
            raw_p = cres.chi2_p_value
            sample_b = cres.n_baseline_valid
            sample_c = cres.n_current_valid
            lims = list(cres.limitations)

            if cres.unseen_categories:
                warnings.append(
                    f"{len(cres.unseen_categories)} unseen category value(s) "
                    f"({cres.unseen_mass_current:.1%} of observed current rows)."
                )
            if cres.chi2_status == "skipped":
                warnings.append(f"Chi-square skipped: {cres.chi2_reason}")

            if sample_b == 0 or sample_c == 0:
                status = "all_missing"
                alert = False
                alert_reason = "No observed non-missing categories in baseline or current window."
                adj_p = None
                bh_inc = False
                bh_rej = None
            elif sample_b < min_n or sample_c < min_n:
                status = "insufficient_sample"
                alert = False
                alert_reason = (
                    f"Insufficient observed samples "
                    f"(baseline={sample_b}, current={sample_c}, min={min_n})."
                )
                adj_p = None
                bh_inc = False
                bh_rej = None
            elif f_bh is not None and effect is not None:
                adj_p, bh_rej = f_bh
                bh_inc = True
                effect_ok = effect >= cfg.js_threshold
                if effect_ok and bh_rej:
                    status = "drift_detected"
                    alert = True
                    alert_reason = (
                        f"JS={effect:.3f} >= {cfg.js_threshold:.2f}, TVD={cres.total_variation:.3f}, "
                        f"and BH adj p={adj_p:.4g} <= {cfg.alpha}."
                    )
                elif effect_ok and not bh_rej:
                    status = "effect_only_not_significant"
                    alert = False
                    alert_reason = (
                        f"JS={effect:.3f} >= {cfg.js_threshold:.2f}, but BH adj p={adj_p:.4g} "
                        f"> {cfg.alpha} (insufficient statistical evidence)."
                    )
                elif not effect_ok and bh_rej:
                    status = "significant_negligible_effect"
                    alert = False
                    alert_reason = (
                        f"BH adj p={adj_p:.4g} <= {cfg.alpha}, but JS={effect:.3f} < "
                        f"effect threshold {cfg.js_threshold:.2f} (p-value alone does not alert)."
                    )
                else:
                    status = "stable"
                    alert = False
                    alert_reason = (
                        f"JS={effect:.3f} < {cfg.js_threshold:.2f}, BH adj p={adj_p:.4g}."
                    )
            else:
                # Chi-square validly skipped (e.g., sparse unseen categories or constant baseline)
                assert effect is not None
                adj_p = None
                bh_inc = False
                bh_rej = None
                if effect >= cfg.js_threshold:
                    status = "drift_detected_effect_only"
                    alert = True
                    alert_reason = (
                        f"JS={effect:.3f} >= {cfg.js_threshold:.2f} "
                        f"(TVD={cres.total_variation:.3f}); chi-square skipped "
                        f"({cres.chi2_reason}), alerted on effect size."
                    )
                else:
                    status = "stable"
                    alert = False
                    alert_reason = (
                        f"JS={effect:.3f} < {cfg.js_threshold:.2f}; "
                        f"chi-square skipped ({cres.chi2_reason})."
                    )

            reports.append(
                FeatureDriftReport(
                    rank=0,
                    feature=col,
                    feature_type="categorical",
                    primary_metric=primary_metric,
                    primary_effect_size=effect,
                    raw_p_value=raw_p,
                    adj_p_value=adj_p,
                    bh_included=bh_inc,
                    bh_rejected=bh_rej,
                    sample_size_baseline=sample_b,
                    sample_size_current=sample_c,
                    status=status,
                    alert=alert,
                    alert_reason=alert_reason,
                    missingness=miss_final,
                    numeric=None,
                    categorical=cres,
                    warnings=warnings,
                    limitations=lims,
                )
            )

    # Deterministic ranking: alerted first, then missingness alerts, then primary effect size desc,
    # then missingness abs delta desc, then feature name asc.
    reports.sort(
        key=lambda r: (
            0 if r.alert else 1,
            0 if r.missingness.alert else 1,
            -(r.primary_effect_size if r.primary_effect_size is not None else -1.0),
            -r.missingness.abs_delta,
            r.feature,
        )
    )
    ranked: list[FeatureDriftReport] = []
    for idx, rep in enumerate(reports, start=1):
        ranked.append(
            FeatureDriftReport(
                rank=idx,
                feature=rep.feature,
                feature_type=rep.feature_type,
                primary_metric=rep.primary_metric,
                primary_effect_size=rep.primary_effect_size,
                raw_p_value=rep.raw_p_value,
                adj_p_value=rep.adj_p_value,
                bh_included=rep.bh_included,
                bh_rejected=rep.bh_rejected,
                sample_size_baseline=rep.sample_size_baseline,
                sample_size_current=rep.sample_size_current,
                status=rep.status,
                alert=rep.alert,
                alert_reason=rep.alert_reason,
                missingness=rep.missingness,
                numeric=rep.numeric,
                categorical=rep.categorical,
                warnings=rep.warnings,
                limitations=rep.limitations,
            )
        )
    return ranked, bh_summary
