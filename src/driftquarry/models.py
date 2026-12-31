"""Structured, JSON-serializable data models for DriftQuarry reports."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


def _sanitize_for_json(obj: Any) -> Any:
    """Convert dataclasses, numpy scalars, and non-finite floats into JSON-safe values."""
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _sanitize_for_json(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, 10)
    if isinstance(obj, int):
        return obj
    if obj is None or isinstance(obj, str):
        return obj
    # Handle numpy scalars without requiring a direct numpy import
    item = getattr(obj, "item", None)
    if callable(item):
        return _sanitize_for_json(item())
    return str(obj)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "info" | "warning" | "error"
    code: str
    message: str
    column: str | None = None


@dataclass(frozen=True)
class DatasetManifest:
    schema_version: str
    tool_version: str
    seed: int
    baseline_name: str
    baseline_sha256: str
    baseline_rows: int
    baseline_columns: int
    current_name: str
    current_sha256: str
    current_rows: int
    current_columns: int
    config_sha256: str
    feature_columns: list[str]
    feature_types: dict[str, str]
    role_columns_present: dict[str, bool]
    python_version: str
    library_versions: dict[str, str]
    source_rows_exported: bool = False


@dataclass(frozen=True)
class ValidationSummary:
    ok: bool
    feature_count: int
    numeric_features: list[str]
    categorical_features: list[str]
    extra_columns_in_current: list[str]
    issues: list[ValidationIssue] = field(default_factory=list)


@dataclass(frozen=True)
class MissingnessResult:
    column: str
    n_baseline_total: int
    n_current_total: int
    n_baseline_missing: int
    n_current_missing: int
    rate_baseline: float
    rate_current: float
    delta: float
    abs_delta: float
    test_method: str  # "two_prop_z" | "fisher_exact" | "none_zero_variance" | "insufficient_sample"
    raw_p_value: float | None
    adj_p_value: float | None = None
    bh_rejected: bool | None = None
    status: str = "stable"
    alert: bool = False
    reason: str = ""


@dataclass(frozen=True)
class NumericHistogram:
    bin_edges: list[float]
    baseline_counts: list[int]
    current_counts: list[int]
    baseline_density: list[float]
    current_density: list[float]


@dataclass(frozen=True)
class PSIBin:
    lower: float | None
    upper: float | None
    baseline_prop: float
    current_prop: float
    baseline_count: int
    current_count: int
    contribution: float


@dataclass(frozen=True)
class PSIResult:
    value: float | None
    tier: str  # "stable" | "moderate" | "major" | "undefined"
    status: str  # "ok" | "degenerate_bins" | "insufficient_sample" | "all_missing"
    reason: str
    bins: list[PSIBin] = field(default_factory=list)
    n_bins_used: int = 0
    epsilon: float = 1e-6
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NumericDriftResult:
    n_baseline_valid: int
    n_current_valid: int
    n_baseline_inf: int
    n_current_inf: int
    baseline_mean: float | None
    current_mean: float | None
    baseline_std: float | None
    current_std: float | None
    baseline_median: float | None
    current_median: float | None
    baseline_iqr: float | None
    current_iqr: float | None
    ks_statistic: float | None
    ks_p_value: float | None
    ks_status: str
    ks_reason: str
    psi: PSIResult
    histogram: NumericHistogram | None = None
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CategoryDistribution:
    categories: list[str]
    baseline_props: list[float]
    current_props: list[float]
    baseline_counts: list[int]
    current_counts: list[int]
    grouped_other_count: int = 0


@dataclass(frozen=True)
class CategoricalDriftResult:
    n_baseline_valid: int
    n_current_valid: int
    n_unique_baseline: int
    n_unique_current: int
    unseen_categories: list[str]
    unseen_count_current: int
    unseen_mass_current: float
    disappeared_categories: list[str]
    js_distance: float | None
    total_variation: float | None
    chi2_statistic: float | None
    chi2_p_value: float | None
    chi2_dof: int | None
    chi2_status: str  # "ok" | "skipped"
    chi2_reason: str
    distribution: CategoryDistribution | None = None
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FeatureDriftReport:
    rank: int
    feature: str
    feature_type: str  # "numeric" | "categorical"
    primary_metric: str  # "ks_statistic" | "js_distance" | "none"
    primary_effect_size: float | None
    raw_p_value: float | None
    adj_p_value: float | None
    bh_included: bool
    bh_rejected: bool | None
    sample_size_baseline: int
    sample_size_current: int
    status: str
    alert: bool
    alert_reason: str
    missingness: MissingnessResult
    numeric: NumericDriftResult | None = None
    categorical: CategoricalDriftResult | None = None
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BHSummary:
    alpha: float
    family_definition: str
    n_tests_included: int
    n_rejected: int
    included_test_ids: list[str]


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float | None
    status: str  # "ok" | "undefined" | "insufficient_sample"
    reason: str = ""
    ci_low: float | None = None
    ci_high: float | None = None


@dataclass(frozen=True)
class MetricDeltaResult:
    name: str
    baseline: float | None
    current: float | None
    delta: float | None  # current - baseline
    ci_low: float | None
    ci_high: float | None
    threshold: float | None
    direction: str  # "higher_is_better" | "lower_is_better"
    status: str  # "ok" | "undefined" | "insufficient_sample"
    alert: bool
    reason: str


@dataclass(frozen=True)
class PerformanceSummary:
    available: bool
    status: str  # "ok" | "unavailable" | "insufficient_sample"
    reason: str
    n_total: int
    n_labeled: int
    n_valid_predictions: int
    n_valid_probabilities: int
    classes: list[str] = field(default_factory=list)
    positive_label: str | None = None
    confusion_matrix: list[list[int]] = field(default_factory=list)
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    n_bootstrap: int = 0
    ci_level: float = 0.95
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PerformanceComparison:
    available: bool
    status: str  # "ok" | "unavailable" | "insufficient_sample"
    reason: str
    baseline: PerformanceSummary
    current: PerformanceSummary
    deltas: dict[str, MetricDeltaResult] = field(default_factory=dict)
    alert: bool = False
    alert_reasons: list[str] = field(default_factory=list)
    interpretation: str = ""


@dataclass(frozen=True)
class ComparisonReport:
    schema_version: str
    tool_version: str
    window_name: str
    overall_status: str  # "ok" | "alert" | "warning" | "insufficient_data"
    alert_triggered: bool
    data_drift_alert: bool
    missingness_alert: bool
    performance_alert: bool
    alert_reasons: list[str]
    narrative_summary: str
    config_summary: dict[str, Any]
    manifest: DatasetManifest
    validation: ValidationSummary
    bh_summary: BHSummary
    ranked_features: list[FeatureDriftReport]
    performance: PerformanceComparison
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_for_json(asdict(self))  # type: ignore[no-any-return]


@dataclass(frozen=True)
class WindowOutcomeSummary:
    window_name: str
    overall_status: str
    data_drift_alert: bool
    missingness_alert: bool
    performance_alert: bool
    n_feature_alerts: int
    n_missingness_alerts: int
    n_rows_current: int
    n_labeled_current: int
    max_numeric_ks: float | None
    max_categorical_js: float | None
    max_missingness_delta: float | None
    baseline_macro_f1: float | None
    current_macro_f1: float | None
    current_macro_f1_ci: tuple[float | None, float | None]
    delta_macro_f1: float | None
    baseline_accuracy: float | None
    current_accuracy: float | None
    baseline_brier: float | None
    current_brier: float | None
    baseline_roc_auc: float | None
    current_roc_auc: float | None
    latent_scenario: str | None = None
    expected_data_drift: bool | None = None
    expected_performance_drop: bool | None = None


@dataclass(frozen=True)
class MultiWindowReport:
    schema_version: str
    tool_version: str
    title: str
    seed: int
    config_summary: dict[str, Any]
    baseline_info: dict[str, Any]
    windows: list[ComparisonReport]
    window_outcomes: list[WindowOutcomeSummary]
    experiment_evaluation: dict[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_for_json(asdict(self))  # type: ignore[no-any-return]
