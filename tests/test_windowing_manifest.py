"""Tests for window slicing and dataset manifest."""

from __future__ import annotations

import pandas as pd
import pytest

from driftquarry.config import LimitsConfig
from driftquarry.validation import DataValidationError
from driftquarry.windowing import slice_fixed_windows, split_by_window_column


def test_split_by_window_column_and_limits() -> None:
    df = pd.DataFrame({"win": ["w2", "w1", "w2", "w1"], "x": [1, 2, 3, 4]})
    slices = split_by_window_column(df, "win", LimitsConfig(max_windows=5))
    assert [name for name, _ in slices] == ["w1", "w2"]
    assert len(slices[0][1]) == 2

    with pytest.raises(DataValidationError, match="max_windows|exceeding limit"):
        split_by_window_column(df, "win", LimitsConfig(max_windows=1))

    df_na = pd.DataFrame({"win": ["w1", None], "x": [1, 2]})
    with pytest.raises(DataValidationError, match="missing values"):
        split_by_window_column(df_na, "win", LimitsConfig())


def test_slice_fixed_windows() -> None:
    df = pd.DataFrame({"x": list(range(10))})
    slices = slice_fixed_windows(df, window_size=4, limits=LimitsConfig(max_windows=5))
    assert [len(part) for _, part in slices] == [4, 4, 2]
    assert [name for name, _ in slices] == ["window_01", "window_02", "window_03"]

    with pytest.raises(DataValidationError, match="exceeding limit"):
        slice_fixed_windows(df, window_size=2, limits=LimitsConfig(max_windows=3))
