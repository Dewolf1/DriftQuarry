"""End-to-end comparison and multi-window orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from driftquarry import __version__
from driftquarry.config import Config
from driftquarry.drift import evaluate_all_features
from driftquarry.models import (
    ComparisonReport,
    MultiWindowReport,
    WindowOutcomeSummary,
)
from driftquarry.performance import compare_performance
from driftquarry.validation import (
    compute_bytes_sha256,
    safe_load_csv,
    validate_pair_dataframes,
)
from driftquarry.windowing import SCHEMA_VERSION, build_manifest

GLOBAL_LIMITATIONS = [
    "Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.",
    "Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.",
    "Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.",
    "Bootstrap confidence intervals reflect sampling variability under IID draws within each window.",
    "No raw source rows are exported in reports by default.",
]


def _config_sha256(config: Config) -> str:
    payload = json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return compute_bytes_sha256(payload)


def compare_dataframes(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config: Config,
    *,
    window_name: str = "current",
    baseline_name: str = "baseline",
    current_name: str = "current",
    baseline_path: Path | None = None,
    current_path: Path | None = None,
    baseline_sha256: str = "",
    current_sha256: str = "",
) -> ComparisonReport:
    """Compare validated baseline and current DataFrames into a structured ComparisonReport."""
    pair = validate_pair_dataframes(
        baseline_df,
        current_df,
        config,
        baseline_sha256=baseline_sha256,
        current_sha256=current_sha256,
    )

    ranked_features, bh_summary = evaluate_all_features(
        pair.baseline_df,
        pair.current_df,
        pair.feature_columns,
        pair.feature_types,
        config,
    )

    feature_alerts = [f for f in ranked_features if f.alert]
    miss_alerts = [f for f in ranked_features if f.missingness.alert]
    data_drift_alert = len(feature_alerts) > 0
    missingness_alert = len(miss_alerts) > 0

    performance = compare_performance(
        pair.baseline_df,
        pair.current_df,
        config.columns,
        config.performance,
        seed=config.seed,
        data_drift_alert=data_drift_alert,
        missingness_alert=missingness_alert,
    )

    perf_alert = performance.alert
    alert_triggered = data_drift_alert or missingness_alert or perf_alert

    alert_reasons: list[str] = []
    for f in feature_alerts:
        alert_reasons.append(f"[data_drift] {f.feature}: {f.alert_reason}")
    for f in miss_alerts:
        alert_reasons.append(f"[missingness] {f.feature}: {f.missingness.reason}")
    for r in performance.alert_reasons:
        alert_reasons.append(f"[performance] {r}")

    has_uncertain = any(
        f.status == "effect_only_not_significant"
        or f.missingness.status == "effect_only_not_significant"
        for f in ranked_features
    )
    all_insufficient = all(
        f.status in {"insufficient_sample", "all_missing"} for f in ranked_features
    )

    if alert_triggered:
        overall_status = "alert"
    elif all_insufficient:
        overall_status = "insufficient_data"
    elif has_uncertain:
        overall_status = "warning"
    else:
        overall_status = "ok"

    parts: list[str] = []
    if data_drift_alert:
        names = ", ".join(f.feature for f in feature_alerts[:5])
        parts.append(f"Data drift alert on {len(feature_alerts)} feature(s): {names}.")
    if missingness_alert:
        names = ", ".join(f.feature for f in miss_alerts[:5])
        parts.append(f"Missingness shift alert on {len(miss_alerts)} feature(s): {names}.")
    if perf_alert:
        parts.append(f"Performance degradation alert ({len(performance.alert_reasons)} metric(s)).")
    if not parts:
        if all_insufficient:
            parts.append("Insufficient sample size across features to test for drift.")
        elif has_uncertain:
            parts.append(
                "No confirmed alerts; some features exceeded effect threshold without "
                "BH-adjusted statistical significance."
            )
        else:
            parts.append("No confirmed data drift, missingness, or performance alerts.")
    parts.append(performance.interpretation)
    narrative = " ".join(parts)

    manifest = build_manifest(
        config=config,
        baseline_path=baseline_path,
        current_path=current_path,
        baseline_name=baseline_name,
        current_name=current_name,
        baseline_sha256=pair.baseline_sha256,
        current_sha256=pair.current_sha256,
        baseline_rows=len(pair.baseline_df),
        baseline_columns=len(pair.baseline_df.columns),
        current_rows=len(pair.current_df),
        current_columns=len(pair.current_df.columns),
        config_sha256=_config_sha256(config),
        feature_columns=pair.feature_columns,
        feature_types=pair.feature_types,
        role_columns_present=pair.role_columns_present,
    )

    config_summary: dict[str, Any] = {
        "seed": config.seed,
        "alpha": config.drift.alpha,
        "ks_threshold": config.drift.ks_threshold,
        "psi_bins": config.drift.psi_bins,
        "psi_threshold": config.drift.psi_threshold,
        "js_threshold": config.drift.js_threshold,
        "missingness_threshold": config.drift.missingness_threshold,
        "min_sample_size": config.limits.min_sample_size,
        "n_bootstrap": config.performance.n_bootstrap,
        "ci_level": config.performance.ci_level,
        "macro_f1_drop_threshold": config.performance.macro_f1_drop_threshold,
        "accuracy_drop_threshold": config.performance.accuracy_drop_threshold,
        "brier_increase_threshold": config.performance.brier_increase_threshold,
        "roc_auc_drop_threshold": config.performance.roc_auc_drop_threshold,
        "require_ci_excludes_zero": config.performance.require_ci_excludes_zero,
    }

    return ComparisonReport(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        window_name=window_name,
        overall_status=overall_status,
        alert_triggered=alert_triggered,
        data_drift_alert=data_drift_alert,
        missingness_alert=missingness_alert,
        performance_alert=perf_alert,
        alert_reasons=alert_reasons,
        narrative_summary=narrative,
        config_summary=config_summary,
        manifest=manifest,
        validation=pair.summary,
        bh_summary=bh_summary,
        ranked_features=ranked_features,
        performance=performance,
        limitations=list(GLOBAL_LIMITATIONS),
    )


def compare_csv_files(
    baseline_path: Path,
    current_path: Path,
    config: Config,
    *,
    window_name: str | None = None,
) -> ComparisonReport:
    """Safely load two CSV files and produce a ComparisonReport."""
    b_df, b_sha = safe_load_csv(baseline_path, config.limits, label="baseline")
    c_df, c_sha = safe_load_csv(current_path, config.limits, label="current")
    return compare_dataframes(
        b_df,
        c_df,
        config,
        window_name=window_name or current_path.stem,
        baseline_name=baseline_path.name,
        current_name=current_path.name,
        baseline_path=baseline_path,
        current_path=current_path,
        baseline_sha256=b_sha,
        current_sha256=c_sha,
    )


def summarize_window_outcome(
    report: ComparisonReport,
    *,
    latent_scenario: str | None = None,
    expected_data_drift: bool | None = None,
    expected_performance_drop: bool | None = None,
) -> WindowOutcomeSummary:
    num_ks = [
        f.numeric.ks_statistic
        for f in report.ranked_features
        if f.numeric is not None and f.numeric.ks_statistic is not None
    ]
    cat_js = [
        f.categorical.js_distance
        for f in report.ranked_features
        if f.categorical is not None and f.categorical.js_distance is not None
    ]
    miss_d = [f.missingness.abs_delta for f in report.ranked_features]

    def _m_val(summary: Any, name: str) -> float | None:
        if not summary.available:
            return None
        m = summary.metrics.get(name)
        return m.value if m is not None else None

    def _m_ci(summary: Any, name: str) -> tuple[float | None, float | None]:
        if not summary.available:
            return (None, None)
        m = summary.metrics.get(name)
        return (m.ci_low, m.ci_high) if m is not None else (None, None)

    b_sum = report.performance.baseline
    c_sum = report.performance.current
    d_f1 = report.performance.deltas.get("macro_f1")

    return WindowOutcomeSummary(
        window_name=report.window_name,
        overall_status=report.overall_status,
        data_drift_alert=report.data_drift_alert,
        missingness_alert=report.missingness_alert,
        performance_alert=report.performance_alert,
        n_feature_alerts=sum(1 for f in report.ranked_features if f.alert),
        n_missingness_alerts=sum(1 for f in report.ranked_features if f.missingness.alert),
        n_rows_current=report.manifest.current_rows,
        n_labeled_current=c_sum.n_labeled if c_sum.available else 0,
        max_numeric_ks=max(num_ks) if num_ks else None,
        max_categorical_js=max(cat_js) if cat_js else None,
        max_missingness_delta=max(miss_d) if miss_d else None,
        baseline_macro_f1=_m_val(b_sum, "macro_f1"),
        current_macro_f1=_m_val(c_sum, "macro_f1"),
        current_macro_f1_ci=_m_ci(c_sum, "macro_f1"),
        delta_macro_f1=d_f1.delta if d_f1 is not None else None,
        baseline_accuracy=_m_val(b_sum, "accuracy"),
        current_accuracy=_m_val(c_sum, "accuracy"),
        baseline_brier=_m_val(b_sum, "brier_score"),
        current_brier=_m_val(c_sum, "brier_score"),
        baseline_roc_auc=_m_val(b_sum, "roc_auc"),
        current_roc_auc=_m_val(c_sum, "roc_auc"),
        latent_scenario=latent_scenario,
        expected_data_drift=expected_data_drift,
        expected_performance_drop=expected_performance_drop,
    )


def build_multi_window_report(
    *,
    title: str,
    config: Config,
    reports: list[ComparisonReport],
    outcomes: list[WindowOutcomeSummary],
    experiment_evaluation: dict[str, Any] | None = None,
) -> MultiWindowReport:
    baseline_info: dict[str, Any] = {}
    if reports:
        first = reports[0]
        baseline_info = {
            "name": first.manifest.baseline_name,
            "sha256": first.manifest.baseline_sha256,
            "rows": first.manifest.baseline_rows,
            "columns": first.manifest.baseline_columns,
            "feature_count": first.validation.feature_count,
            "numeric_features": first.validation.numeric_features,
            "categorical_features": first.validation.categorical_features,
            "config_sha256": first.manifest.config_sha256,
            "python_version": first.manifest.python_version,
            "library_versions": first.manifest.library_versions,
            "source_rows_exported": False,
        }
    return MultiWindowReport(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        title=title,
        seed=config.seed,
        config_summary=reports[0].config_summary if reports else {},
        baseline_info=baseline_info,
        windows=reports,
        window_outcomes=outcomes,
        experiment_evaluation=experiment_evaluation,
        limitations=list(GLOBAL_LIMITATIONS),
    )
