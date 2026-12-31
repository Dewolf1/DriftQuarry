"""Safe, bounded CSV loading and schema/type validation."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from driftquarry.config import Config, LimitsConfig
from driftquarry.models import ValidationIssue, ValidationSummary

DISALLOWED_EXTENSIONS = {
    ".pkl",
    ".pickle",
    ".joblib",
    ".pt",
    ".pth",
    ".onnx",
    ".h5",
    ".hdf5",
    ".pb",
    ".safetensors",
    ".dill",
    ".cloudpickle",
    ".py",
    ".sh",
}

ALLOWED_EXTENSIONS = {".csv"}


class DataValidationError(ValueError):
    """Raised when input files, schemas, or bounds violate safety/data rules."""


@dataclass(frozen=True)
class ValidatedPair:
    baseline_df: pd.DataFrame
    current_df: pd.DataFrame
    baseline_sha256: str
    current_sha256: str
    feature_columns: list[str]
    feature_types: dict[str, str]
    role_columns_present: dict[str, bool]
    summary: ValidationSummary


def compute_file_sha256(path: Path) -> str:
    """Stream SHA-256 hash of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inspect_csv_header(path: Path, limits: LimitsConfig, label: str) -> list[str]:
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise DataValidationError(f"{label} CSV file is empty: {path}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(f"{label} CSV file is not valid UTF-8: {path}") from exc
    except (OSError, csv.Error) as exc:
        raise DataValidationError(f"Failed to read {label} CSV header ({path}): {exc}") from exc

    if not header:
        raise DataValidationError(f"{label} CSV has no columns: {path}")
    if len(header) > limits.max_columns:
        raise DataValidationError(
            f"{label} CSV has {len(header)} columns, exceeding max_columns limit {limits.max_columns}."
        )
    cleaned = [col.strip() for col in header]
    if any(not col for col in cleaned):
        raise DataValidationError(f"{label} CSV contains an empty column name.")
    if len(set(cleaned)) != len(cleaned):
        seen: set[str] = set()
        dupes: list[str] = []
        for col in cleaned:
            if col in seen and col not in dupes:
                dupes.append(col)
            seen.add(col)
        raise DataValidationError(f"{label} CSV contains duplicate column name(s): {dupes}")
    return cleaned


def safe_load_csv(path: Path, limits: LimitsConfig, label: str = "dataset") -> tuple[pd.DataFrame, str]:
    """Validate file safety/bounds and load a CSV into a DataFrame."""
    if not path.exists():
        raise DataValidationError(f"{label} file not found: {path}")
    if not path.is_file():
        raise DataValidationError(f"{label} path is not a regular file: {path}")

    suffix = path.suffix.lower()
    if suffix in DISALLOWED_EXTENSIONS:
        raise DataValidationError(
            f"Refusing to load serialized/executable file type '{suffix}' for {label}: {path}"
        )
    if suffix not in ALLOWED_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file extension '{suffix}' for {label}; expected .csv."
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise DataValidationError(f"{label} file is empty (0 bytes): {path}")
    if size_bytes > limits.max_file_bytes:
        raise DataValidationError(
            f"{label} file size ({size_bytes} bytes) exceeds limit ({limits.max_file_bytes} bytes)."
        )

    header = _inspect_csv_header(path, limits, label)
    sha256 = compute_file_sha256(path)

    try:
        df = pd.read_csv(
            path,
            nrows=limits.max_rows + 1,
            keep_default_na=True,
            on_bad_lines="error",
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise DataValidationError(f"Failed to parse {label} CSV ({path}): {exc}") from exc

    # Strip whitespace from column names to match header validation
    df.columns = header
    if len(df) == 0:
        raise DataValidationError(f"{label} CSV contains header only (0 data rows): {path}")
    if len(df) > limits.max_rows:
        raise DataValidationError(
            f"{label} CSV exceeds max_rows limit of {limits.max_rows} rows."
        )
    return df, sha256


def _is_bool_series(s: pd.Series) -> bool:
    return bool(pd.api.types.is_bool_dtype(s.dtype))


def _is_numeric_series(s: pd.Series) -> bool:
    if _is_bool_series(s):
        return False
    return bool(pd.api.types.is_numeric_dtype(s.dtype))


def _try_coerce_numeric(s: pd.Series) -> tuple[pd.Series, int]:
    """Coerce a series to float64, returning (coerced_series, count_newly_nan)."""
    non_null = s.notna()
    coerced = pd.to_numeric(s, errors="coerce").astype("float64")
    newly_nan = int((non_null & coerced.isna()).sum())
    return coerced, newly_nan


def _normalize_categorical(s: pd.Series) -> pd.Series:
    """Convert non-missing values to stripped strings, preserving missing as pd.NA."""
    mask = s.isna()
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    if (~mask).any():
        out.loc[~mask] = s.loc[~mask].astype(str)
    return out


def validate_pair_dataframes(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config: Config,
    *,
    baseline_sha256: str = "",
    current_sha256: str = "",
) -> ValidatedPair:
    """Validate schema compatibility, types, bounds, and quality between two DataFrames."""
    limits = config.limits
    cols_cfg = config.columns
    issues: list[ValidationIssue] = []

    for label, df in (("baseline", baseline_df), ("current", current_df)):
        if len(df) == 0:
            raise DataValidationError(f"{label} dataset has 0 rows.")
        if len(df) > limits.max_rows:
            raise DataValidationError(
                f"{label} dataset has {len(df)} rows, exceeding limit {limits.max_rows}."
            )
        if len(df.columns) > limits.max_columns:
            raise DataValidationError(
                f"{label} dataset has {len(df.columns)} columns, "
                f"exceeding limit {limits.max_columns}."
            )
        if df.columns.duplicated().any():
            dupes = df.columns[df.columns.duplicated()].tolist()
            raise DataValidationError(f"{label} dataset has duplicate column names: {dupes}")

    role_cols = cols_cfg.role_columns()
    baseline_cols = list(baseline_df.columns)
    current_col_set = set(current_df.columns)

    feature_columns = [c for c in baseline_cols if c not in role_cols]
    if not feature_columns:
        raise DataValidationError(
            "No feature columns found after excluding configured role/ignored columns."
        )

    missing_features = [c for c in feature_columns if c not in current_col_set]
    if missing_features:
        raise DataValidationError(
            f"Schema mismatch: feature column(s) missing from current dataset: {missing_features}"
        )

    extra_columns = sorted(
        c for c in current_df.columns if c not in set(baseline_cols) and c not in role_cols
    )
    if extra_columns:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="extra_columns_in_current",
                message=(
                    f"Current dataset contains {len(extra_columns)} extra non-role column(s) "
                    f"not present in baseline: {extra_columns[:10]}"
                ),
            )
        )

    # Check if unknown feature_types override references absent column
    for col_name in config.columns.feature_types:
        if col_name not in baseline_df.columns:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="unused_feature_type_override",
                    message=f"feature_types override for absent column '{col_name}' was ignored.",
                    column=col_name,
                )
            )

    b_out = baseline_df.copy()
    c_out = current_df.copy()
    feature_types: dict[str, str] = {}
    numeric_features: list[str] = []
    categorical_features: list[str] = []

    for col in feature_columns:
        bs = b_out[col]
        cs = c_out[col]
        override = cols_cfg.feature_types.get(col)

        b_all_null = bool(bs.isna().all())
        c_all_null = bool(cs.isna().all())

        if override == "numeric":
            ftype = "numeric"
        elif override == "categorical":
            ftype = "categorical"
        elif b_all_null and c_all_null:
            ftype = "categorical" if (bs.dtype == object or pd.api.types.is_string_dtype(bs.dtype)) else "numeric"
        elif b_all_null:
            ftype = "numeric" if _is_numeric_series(cs) else "categorical"
        elif _is_numeric_series(bs):
            ftype = "numeric"
        else:
            ftype = "categorical"

        if ftype == "numeric":
            b_num, b_bad = _try_coerce_numeric(bs)
            c_num, c_bad = _try_coerce_numeric(cs)
            b_non_null = int(bs.notna().sum())
            c_non_null = int(cs.notna().sum())
            if b_bad > 0 and override != "numeric" and b_bad == b_non_null:
                raise DataValidationError(
                    f"Column '{col}' could not be parsed as numeric in baseline."
                )
            if c_bad > 0 and c_bad == c_non_null and c_non_null > 0:
                raise DataValidationError(
                    f"Type mismatch on column '{col}': baseline is numeric, "
                    f"but all {c_non_null} non-missing values in current are non-numeric."
                )
            if b_bad > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="coerced_non_numeric_baseline",
                        message=f"Coerced {b_bad} non-numeric value(s) to missing in baseline.",
                        column=col,
                    )
                )
            if c_bad > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="coerced_non_numeric_current",
                        message=f"Coerced {c_bad} non-numeric value(s) to missing in current.",
                        column=col,
                    )
                )
            b_inf = int(np.isinf(b_num.to_numpy(dtype=float, na_value=np.nan)).sum())
            c_inf = int(np.isinf(c_num.to_numpy(dtype=float, na_value=np.nan)).sum())
            if b_inf > 0 or c_inf > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="infinite_values",
                        message=f"Non-finite values detected (baseline={b_inf}, current={c_inf}).",
                        column=col,
                    )
                )
            b_finite = b_num[np.isfinite(b_num.to_numpy(dtype=float, na_value=np.nan))]
            c_finite = c_num[np.isfinite(c_num.to_numpy(dtype=float, na_value=np.nan))]
            if b_finite.empty:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="all_missing_baseline",
                        message="Column has no finite observed values in baseline.",
                        column=col,
                    )
                )
            elif b_finite.nunique() <= 1:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="constant_baseline",
                        message="Column is constant in baseline.",
                        column=col,
                    )
                )
            if c_finite.empty:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="all_missing_current",
                        message="Column has no finite observed values in current.",
                        column=col,
                    )
                )
            b_out[col] = b_num
            c_out[col] = c_num
            numeric_features.append(col)
        else:
            b_cat = _normalize_categorical(bs)
            c_cat = _normalize_categorical(cs)
            b_vals = set(b_cat.dropna().unique().tolist())
            c_vals = set(c_cat.dropna().unique().tolist())
            all_vals = b_vals | c_vals
            if len(all_vals) > limits.max_categories:
                raise DataValidationError(
                    f"Categorical column '{col}' has {len(all_vals)} distinct categories, "
                    f"exceeding limit {limits.max_categories}."
                )
            if not b_vals:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="all_missing_baseline",
                        message="Column has no observed categories in baseline.",
                        column=col,
                    )
                )
            elif len(b_vals) == 1:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="constant_baseline",
                        message="Column has only a single category in baseline.",
                        column=col,
                    )
                )
            if not c_vals:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="all_missing_current",
                        message="Column has no observed categories in current.",
                        column=col,
                    )
                )
            unseen = sorted(c_vals - b_vals)
            if unseen and b_vals:
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="unseen_categories",
                        message=(
                            f"{len(unseen)} unseen category value(s) in current: "
                            f"{unseen[:5]}"
                        ),
                        column=col,
                    )
                )
            b_out[col] = b_cat
            c_out[col] = c_cat
            categorical_features.append(col)

        feature_types[col] = ftype

    # Check sample sizes
    if len(b_out) < limits.min_sample_size or len(c_out) < limits.min_sample_size:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="low_sample_size",
                message=(
                    f"Low sample size (baseline={len(b_out)}, current={len(c_out)}, "
                    f"min_sample_size={limits.min_sample_size}); statistical tests may be skipped."
                ),
            )
        )

    # Check role columns presence
    role_present = {
        "baseline_label": bool(cols_cfg.label and cols_cfg.label in b_out.columns),
        "current_label": bool(cols_cfg.label and cols_cfg.label in c_out.columns),
        "baseline_prediction": bool(cols_cfg.prediction and cols_cfg.prediction in b_out.columns),
        "current_prediction": bool(cols_cfg.prediction and cols_cfg.prediction in c_out.columns),
        "baseline_probability": bool(
            (cols_cfg.probability and cols_cfg.probability in b_out.columns)
            or (
                cols_cfg.probability_columns
                and all(c in b_out.columns for c in cols_cfg.probability_columns.values())
            )
        ),
        "current_probability": bool(
            (cols_cfg.probability and cols_cfg.probability in c_out.columns)
            or (
                cols_cfg.probability_columns
                and all(c in c_out.columns for c in cols_cfg.probability_columns.values())
            )
        ),
    }

    # Check probability column bounds when present
    for win_name, df in (("baseline", b_out), ("current", c_out)):
        prob_cols_to_check: list[str] = []
        if cols_cfg.probability and cols_cfg.probability in df.columns:
            prob_cols_to_check.append(cols_cfg.probability)
        for pcol in cols_cfg.probability_columns.values():
            if pcol in df.columns and pcol not in prob_cols_to_check:
                prob_cols_to_check.append(pcol)
        for pcol in prob_cols_to_check:
            pnum, pbad = _try_coerce_numeric(df[pcol])
            arr = pnum.to_numpy(dtype=float, na_value=np.nan)
            finite = arr[np.isfinite(arr)]
            out_of_range = int(((finite < -1e-9) | (finite > 1.0 + 1e-9)).sum())
            if pbad > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="invalid_probability_values",
                        message=f"{pbad} non-numeric probability value(s) in {win_name}.",
                        column=pcol,
                    )
                )
            if out_of_range > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="probability_out_of_range",
                        message=(
                            f"{out_of_range} probability value(s) outside [0, 1] in {win_name}."
                        ),
                        column=pcol,
                    )
                )

    summary = ValidationSummary(
        ok=not any(i.severity == "error" for i in issues),
        feature_count=len(feature_columns),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        extra_columns_in_current=extra_columns,
        issues=issues,
    )

    return ValidatedPair(
        baseline_df=b_out,
        current_df=c_out,
        baseline_sha256=baseline_sha256,
        current_sha256=current_sha256,
        feature_columns=feature_columns,
        feature_types=feature_types,
        role_columns_present=role_present,
        summary=summary,
    )
