"""Configuration loading and strict validation for DriftQuarry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

MAX_CONFIG_BYTES = 1024 * 1024  # 1 MiB


class ConfigError(ValueError):
    """Raised when configuration YAML is malformed or out of bounds."""


@dataclass(frozen=True)
class ColumnConfig:
    label: str | None = "target"
    prediction: str | None = "prediction"
    probability: str | None = "probability"
    probability_columns: dict[str, str] = field(default_factory=dict)
    positive_label: str | int | float | None = 1
    window: str | None = None
    ignore: tuple[str, ...] = ()
    feature_types: dict[str, str] = field(default_factory=dict)

    def role_columns(self) -> set[str]:
        cols: set[str] = set(self.ignore)
        for col in (self.label, self.prediction, self.probability, self.window):
            if col:
                cols.add(col)
        cols.update(self.probability_columns.values())
        return cols


@dataclass(frozen=True)
class LimitsConfig:
    max_file_bytes: int = 26_214_400  # 25 MiB
    max_rows: int = 100_000
    max_columns: int = 200
    max_windows: int = 50
    max_categories: int = 1_000
    min_sample_size: int = 30
    max_bootstrap_samples: int = 1_000


@dataclass(frozen=True)
class DriftConfig:
    alpha: float = 0.05
    ks_threshold: float = 0.15
    psi_bins: int = 10
    psi_moderate: float = 0.10
    psi_threshold: float = 0.20
    psi_epsilon: float = 1e-6
    js_threshold: float = 0.15
    tvd_threshold: float = 0.15
    missingness_threshold: float = 0.05
    chi2_min_expected: float = 5.0
    chi2_min_expected_fraction: float = 0.80
    histogram_bins: int = 20
    top_categories: int = 12


@dataclass(frozen=True)
class PerformanceConfig:
    min_labeled_samples: int = 30
    n_bootstrap: int = 250
    ci_level: float = 0.95
    macro_f1_drop_threshold: float = 0.05
    accuracy_drop_threshold: float = 0.05
    brier_increase_threshold: float = 0.05
    roc_auc_drop_threshold: float = 0.05
    require_ci_excludes_zero: bool = True


@dataclass(frozen=True)
class ReportingConfig:
    top_k_features: int = 15
    include_source_rows: bool = False


@dataclass(frozen=True)
class Config:
    seed: int = 20260101
    columns: ColumnConfig = field(default_factory=ColumnConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_unknown_keys(section: dict[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(section.keys()) - allowed)
    if extra:
        raise ConfigError(f"Unknown configuration key(s) in '{name}': {', '.join(extra)}")


def _as_dict(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration section '{name}' must be a mapping.")
    return value


def _as_int(value: Any, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Config '{name}' must be an integer, got {type(value).__name__}.")
    if value < minimum:
        raise ConfigError(f"Config '{name}' must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"Config '{name}' must be <= {maximum}, got {value}.")
    return value


def _as_float(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Config '{name}' must be numeric, got {type(value).__name__}.")
    fval = float(value)
    if strict_min and fval <= minimum:
        raise ConfigError(f"Config '{name}' must be > {minimum}, got {fval}.")
    if not strict_min and fval < minimum:
        raise ConfigError(f"Config '{name}' must be >= {minimum}, got {fval}.")
    if maximum is not None:
        if strict_max and fval >= maximum:
            raise ConfigError(f"Config '{name}' must be < {maximum}, got {fval}.")
        if not strict_max and fval > maximum:
            raise ConfigError(f"Config '{name}' must be <= {maximum}, got {fval}.")
    return fval


def _as_opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Config '{name}' must be a non-empty string or null.")
    return value


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Config '{name}' must be a boolean, got {type(value).__name__}.")
    return value


def parse_config(raw: dict[str, Any]) -> Config:
    """Validate and construct a typed Config from a parsed YAML dictionary."""
    allowed_top = {"seed", "columns", "limits", "drift", "performance", "reporting"}
    _check_unknown_keys(raw, allowed_top, "root")

    seed = _as_int(raw.get("seed", 20260101), "seed", minimum=0, maximum=2**32 - 1)

    # columns
    c_raw = _as_dict(raw.get("columns"), "columns")
    _check_unknown_keys(
        c_raw,
        {
            "label",
            "prediction",
            "probability",
            "probability_columns",
            "positive_label",
            "window",
            "ignore",
            "feature_types",
        },
        "columns",
    )
    prob_cols_raw = _as_dict(c_raw.get("probability_columns"), "columns.probability_columns")
    prob_cols: dict[str, str] = {}
    for k, v in prob_cols_raw.items():
        if not isinstance(v, str) or not v.strip():
            raise ConfigError(f"Config 'columns.probability_columns.{k}' must be a column name.")
        prob_cols[str(k)] = v

    ignore_raw = c_raw.get("ignore", [])
    if ignore_raw is None:
        ignore_raw = []
    if not isinstance(ignore_raw, list) or not all(isinstance(x, str) for x in ignore_raw):
        raise ConfigError("Config 'columns.ignore' must be a list of column names.")

    ft_raw = _as_dict(c_raw.get("feature_types"), "columns.feature_types")
    feature_types: dict[str, str] = {}
    for k, v in ft_raw.items():
        if v not in {"numeric", "categorical"}:
            raise ConfigError(
                f"Config 'columns.feature_types.{k}' must be 'numeric' or 'categorical', got {v!r}."
            )
        feature_types[str(k)] = v

    pos_label = c_raw.get("positive_label", 1)
    if pos_label is not None and not isinstance(pos_label, (str, int, float)):
        raise ConfigError("Config 'columns.positive_label' must be str, int, float, or null.")

    columns = ColumnConfig(
        label=_as_opt_str(c_raw.get("label", "target"), "columns.label"),
        prediction=_as_opt_str(c_raw.get("prediction", "prediction"), "columns.prediction"),
        probability=_as_opt_str(c_raw.get("probability", "probability"), "columns.probability"),
        probability_columns=prob_cols,
        positive_label=pos_label,
        window=_as_opt_str(c_raw.get("window"), "columns.window"),
        ignore=tuple(ignore_raw),
        feature_types=feature_types,
    )

    # limits
    l_raw = _as_dict(raw.get("limits"), "limits")
    _check_unknown_keys(
        l_raw,
        {
            "max_file_bytes",
            "max_rows",
            "max_columns",
            "max_windows",
            "max_categories",
            "min_sample_size",
            "max_bootstrap_samples",
        },
        "limits",
    )
    limits = LimitsConfig(
        max_file_bytes=_as_int(
            l_raw.get("max_file_bytes", 26_214_400),
            "limits.max_file_bytes",
            minimum=1024,
            maximum=500_000_000,
        ),
        max_rows=_as_int(
            l_raw.get("max_rows", 100_000),
            "limits.max_rows",
            minimum=1,
            maximum=1_000_000,
        ),
        max_columns=_as_int(
            l_raw.get("max_columns", 200),
            "limits.max_columns",
            minimum=1,
            maximum=2_000,
        ),
        max_windows=_as_int(
            l_raw.get("max_windows", 50),
            "limits.max_windows",
            minimum=1,
            maximum=500,
        ),
        max_categories=_as_int(
            l_raw.get("max_categories", 1_000),
            "limits.max_categories",
            minimum=2,
            maximum=50_000,
        ),
        min_sample_size=_as_int(
            l_raw.get("min_sample_size", 30),
            "limits.min_sample_size",
            minimum=2,
            maximum=100_000,
        ),
        max_bootstrap_samples=_as_int(
            l_raw.get("max_bootstrap_samples", 1_000),
            "limits.max_bootstrap_samples",
            minimum=0,
            maximum=10_000,
        ),
    )

    # drift
    d_raw = _as_dict(raw.get("drift"), "drift")
    _check_unknown_keys(
        d_raw,
        {
            "alpha",
            "ks_threshold",
            "psi_bins",
            "psi_moderate",
            "psi_threshold",
            "psi_epsilon",
            "js_threshold",
            "tvd_threshold",
            "missingness_threshold",
            "chi2_min_expected",
            "chi2_min_expected_fraction",
            "histogram_bins",
            "top_categories",
        },
        "drift",
    )
    psi_moderate = _as_float(d_raw.get("psi_moderate", 0.10), "drift.psi_moderate", minimum=0.0)
    psi_threshold = _as_float(d_raw.get("psi_threshold", 0.20), "drift.psi_threshold", minimum=0.0)
    if psi_threshold < psi_moderate:
        raise ConfigError("Config 'drift.psi_threshold' must be >= 'drift.psi_moderate'.")
    drift = DriftConfig(
        alpha=_as_float(
            d_raw.get("alpha", 0.05), "drift.alpha", minimum=0.0, maximum=1.0,
            strict_min=True, strict_max=True,
        ),
        ks_threshold=_as_float(
            d_raw.get("ks_threshold", 0.15), "drift.ks_threshold", minimum=0.0, maximum=1.0,
        ),
        psi_bins=_as_int(d_raw.get("psi_bins", 10), "drift.psi_bins", minimum=2, maximum=100),
        psi_moderate=psi_moderate,
        psi_threshold=psi_threshold,
        psi_epsilon=_as_float(
            d_raw.get("psi_epsilon", 1e-6), "drift.psi_epsilon", minimum=0.0, maximum=0.1,
            strict_min=True,
        ),
        js_threshold=_as_float(
            d_raw.get("js_threshold", 0.15), "drift.js_threshold", minimum=0.0, maximum=1.0,
        ),
        tvd_threshold=_as_float(
            d_raw.get("tvd_threshold", 0.15), "drift.tvd_threshold", minimum=0.0, maximum=1.0,
        ),
        missingness_threshold=_as_float(
            d_raw.get("missingness_threshold", 0.05),
            "drift.missingness_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        chi2_min_expected=_as_float(
            d_raw.get("chi2_min_expected", 5.0),
            "drift.chi2_min_expected",
            minimum=0.1,
        ),
        chi2_min_expected_fraction=_as_float(
            d_raw.get("chi2_min_expected_fraction", 0.80),
            "drift.chi2_min_expected_fraction",
            minimum=0.0,
            maximum=1.0,
        ),
        histogram_bins=_as_int(
            d_raw.get("histogram_bins", 20), "drift.histogram_bins", minimum=4, maximum=100,
        ),
        top_categories=_as_int(
            d_raw.get("top_categories", 12), "drift.top_categories", minimum=2, maximum=50,
        ),
    )

    # performance
    p_raw = _as_dict(raw.get("performance"), "performance")
    _check_unknown_keys(
        p_raw,
        {
            "min_labeled_samples",
            "n_bootstrap",
            "ci_level",
            "macro_f1_drop_threshold",
            "accuracy_drop_threshold",
            "brier_increase_threshold",
            "roc_auc_drop_threshold",
            "require_ci_excludes_zero",
        },
        "performance",
    )
    performance = PerformanceConfig(
        min_labeled_samples=_as_int(
            p_raw.get("min_labeled_samples", 30),
            "performance.min_labeled_samples",
            minimum=2,
            maximum=limits.max_rows,
        ),
        n_bootstrap=_as_int(
            p_raw.get("n_bootstrap", 250),
            "performance.n_bootstrap",
            minimum=0,
            maximum=limits.max_bootstrap_samples,
        ),
        ci_level=_as_float(
            p_raw.get("ci_level", 0.95),
            "performance.ci_level",
            minimum=0.5,
            maximum=1.0,
            strict_max=True,
        ),
        macro_f1_drop_threshold=_as_float(
            p_raw.get("macro_f1_drop_threshold", 0.05),
            "performance.macro_f1_drop_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        accuracy_drop_threshold=_as_float(
            p_raw.get("accuracy_drop_threshold", 0.05),
            "performance.accuracy_drop_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        brier_increase_threshold=_as_float(
            p_raw.get("brier_increase_threshold", 0.05),
            "performance.brier_increase_threshold",
            minimum=0.0,
            maximum=2.0,
        ),
        roc_auc_drop_threshold=_as_float(
            p_raw.get("roc_auc_drop_threshold", 0.05),
            "performance.roc_auc_drop_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        require_ci_excludes_zero=_as_bool(
            p_raw.get("require_ci_excludes_zero", True),
            "performance.require_ci_excludes_zero",
        ),
    )

    # reporting
    r_raw = _as_dict(raw.get("reporting"), "reporting")
    _check_unknown_keys(r_raw, {"top_k_features", "include_source_rows"}, "reporting")
    include_source_rows = _as_bool(
        r_raw.get("include_source_rows", False), "reporting.include_source_rows"
    )
    if include_source_rows:
        raise ConfigError(
            "Config 'reporting.include_source_rows' cannot be enabled in DriftQuarry MVP "
            "(reports must exclude raw source rows by policy)."
        )
    reporting = ReportingConfig(
        top_k_features=_as_int(
            r_raw.get("top_k_features", 15), "reporting.top_k_features", minimum=1, maximum=200,
        ),
        include_source_rows=False,
    )

    return Config(
        seed=seed,
        columns=columns,
        limits=limits,
        drift=drift,
        performance=performance,
        reporting=reporting,
    )


def load_config(path: Path | None) -> Config:
    """Load YAML config from path, or return defaults if path is None."""
    if path is None:
        return Config()
    if not path.exists() or not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise ConfigError(f"Configuration file exceeds {MAX_CONFIG_BYTES} bytes: {size}")
    try:
        content = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(content)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to parse configuration file {path}: {exc}") from exc
    if raw is None:
        return Config()
    if not isinstance(raw, dict):
        raise ConfigError("Configuration YAML root must be a mapping.")
    return parse_config(raw)
