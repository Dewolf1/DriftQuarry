"""Window slicing and deterministic dataset manifest construction."""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from driftquarry import __version__
from driftquarry.config import Config, LimitsConfig
from driftquarry.models import DatasetManifest
from driftquarry.validation import DataValidationError

SCHEMA_VERSION = "1.0.0"


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def build_manifest(
    *,
    config: Config,
    baseline_path: Path | None,
    current_path: Path | None,
    baseline_name: str,
    current_name: str,
    baseline_sha256: str,
    current_sha256: str,
    baseline_rows: int,
    baseline_columns: int,
    current_rows: int,
    current_columns: int,
    config_sha256: str,
    feature_columns: list[str],
    feature_types: dict[str, str],
    role_columns_present: dict[str, bool],
) -> DatasetManifest:
    """Create a deterministic, privacy-safe dataset manifest (no source rows)."""
    libs = {
        "numpy": _pkg_version("numpy"),
        "pandas": _pkg_version("pandas"),
        "scipy": _pkg_version("scipy"),
        "scikit-learn": _pkg_version("scikit-learn"),
        "PyYAML": _pkg_version("PyYAML"),
    }
    return DatasetManifest(
        schema_version=SCHEMA_VERSION,
        tool_version=__version__,
        seed=config.seed,
        baseline_name=baseline_path.name if baseline_path is not None else baseline_name,
        baseline_sha256=baseline_sha256,
        baseline_rows=baseline_rows,
        baseline_columns=baseline_columns,
        current_name=current_path.name if current_path is not None else current_name,
        current_sha256=current_sha256,
        current_rows=current_rows,
        current_columns=current_columns,
        config_sha256=config_sha256,
        feature_columns=list(feature_columns),
        feature_types=dict(feature_types),
        role_columns_present=dict(role_columns_present),
        python_version=platform.python_version(),
        library_versions=libs,
        source_rows_exported=False,
    )


def split_by_window_column(
    df: pd.DataFrame,
    window_col: str,
    limits: LimitsConfig,
) -> list[tuple[str, pd.DataFrame]]:
    """Split a DataFrame into bounded, deterministically ordered named windows."""
    if window_col not in df.columns:
        raise DataValidationError(f"Configured window column '{window_col}' not found in dataset.")
    if df[window_col].isna().any():
        raise DataValidationError(
            f"Window column '{window_col}' contains missing values; cannot slice cleanly."
        )
    keys = df[window_col].astype(str)
    # Preserve deterministic sorted order of window names
    unique_windows = sorted(keys.unique().tolist())
    if not unique_windows:
        raise DataValidationError(f"Window column '{window_col}' yielded no windows.")
    if len(unique_windows) > limits.max_windows:
        raise DataValidationError(
            f"Dataset contains {len(unique_windows)} windows, "
            f"exceeding limit {limits.max_windows}."
        )
    slices: list[tuple[str, pd.DataFrame]] = []
    for name in unique_windows:
        part = df.loc[keys == name].reset_index(drop=True)
        if len(part) > limits.max_rows:
            raise DataValidationError(
                f"Window '{name}' contains {len(part)} rows, exceeding limit {limits.max_rows}."
            )
        slices.append((name, part))
    return slices


def slice_fixed_windows(
    df: pd.DataFrame,
    window_size: int,
    limits: LimitsConfig,
    prefix: str = "window",
) -> list[tuple[str, pd.DataFrame]]:
    """Slice a DataFrame into contiguous fixed-size windows with explicit bounds."""
    if window_size < 1:
        raise DataValidationError("window_size must be >= 1.")
    n = len(df)
    if n == 0:
        raise DataValidationError("Cannot slice empty DataFrame into windows.")
    n_windows = (n + window_size - 1) // window_size
    if n_windows > limits.max_windows:
        raise DataValidationError(
            f"Fixed slicing produces {n_windows} windows, exceeding limit {limits.max_windows}."
        )
    slices: list[tuple[str, pd.DataFrame]] = []
    for idx in range(n_windows):
        start = idx * window_size
        end = min(start + window_size, n)
        name = f"{prefix}_{idx + 1:02d}"
        slices.append((name, df.iloc[start:end].reset_index(drop=True)))
    return slices
