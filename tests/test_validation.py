"""Validation, safety bounds, and config error tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from driftquarry.config import Config, ConfigError, LimitsConfig, load_config
from driftquarry.validation import DataValidationError, safe_load_csv, validate_pair_dataframes


def test_refuses_serialized_model_files(tmp_path: Path) -> None:
    for ext in (".pkl", ".pickle", ".joblib", ".pt", ".onnx"):
        p = tmp_path / f"model{ext}"
        p.write_bytes(b"not really a model")
        with pytest.raises(DataValidationError, match="serialized/executable"):
            safe_load_csv(p, LimitsConfig(), label="baseline")


def test_rejects_empty_and_header_only_csv(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="empty"):
        safe_load_csv(empty, LimitsConfig())

    header_only = tmp_path / "header.csv"
    header_only.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="0 data rows"):
        safe_load_csv(header_only, LimitsConfig())


def test_rejects_duplicate_columns_and_bounds(tmp_path: Path) -> None:
    dup = tmp_path / "dup.csv"
    dup.write_text("a,b,a\n1,2,3\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="duplicate"):
        safe_load_csv(dup, LimitsConfig())

    many_rows = tmp_path / "rows.csv"
    many_rows.write_text("a\n1\n2\n3\n4\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="max_rows"):
        safe_load_csv(many_rows, LimitsConfig(max_rows=3))

    many_cols = tmp_path / "cols.csv"
    many_cols.write_text("a,b,c,d\n1,2,3,4\n", encoding="utf-8")
    with pytest.raises(DataValidationError, match="max_columns"):
        safe_load_csv(many_cols, LimitsConfig(max_columns=2))

    big = tmp_path / "big.csv"
    big.write_text("a\n" + ("12345\n" * 300), encoding="utf-8")
    with pytest.raises(DataValidationError, match="file size"):
        safe_load_csv(big, LimitsConfig(max_file_bytes=1024))


def test_malformed_schema_missing_column_and_type_mismatch() -> None:
    base = pd.DataFrame({"x": [1.0, 2.0, 3.0], "c": ["a", "b", "c"]})
    missing_col = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(DataValidationError, match="missing from current"):
        validate_pair_dataframes(base, missing_col, Config())

    wrong_type = pd.DataFrame({"x": ["foo", "bar", "baz"], "c": ["a", "b", "c"]})
    with pytest.raises(DataValidationError, match="Type mismatch"):
        validate_pair_dataframes(base, wrong_type, Config())


def test_category_limit_enforced() -> None:
    base = pd.DataFrame({"c": [f"k{i}" for i in range(5)]})
    curr = pd.DataFrame({"c": [f"k{i}" for i in range(5)]})
    cfg = Config(limits=LimitsConfig(max_categories=3))
    with pytest.raises(DataValidationError, match="max_categories|limit"):
        validate_pair_dataframes(base, curr, cfg)


def test_config_validation_rejects_bad_keys_and_source_rows(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad.yaml"
    bad_key.write_text("unknown_section: 123\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown configuration key"):
        load_config(bad_key)

    source_rows = tmp_path / "rows.yaml"
    source_rows.write_text("reporting:\n  include_source_rows: true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="include_source_rows"):
        load_config(source_rows)

    bad_alpha = tmp_path / "alpha.yaml"
    bad_alpha.write_text("drift:\n  alpha: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="drift.alpha"):
        load_config(bad_alpha)
