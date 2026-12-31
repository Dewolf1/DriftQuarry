"""Tests for report determinism, privacy (no source rows), and offline HTML."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from driftquarry.config import Config
from driftquarry.models import ComparisonReport
from driftquarry.pipeline import compare_dataframes
from driftquarry.reporting import render_html, render_json, render_markdown
from tests.conftest import make_synthetic_frame


def test_reports_are_byte_deterministic_and_exclude_source_rows() -> None:
    base = make_synthetic_frame(seed=7, n=120)
    curr = make_synthetic_frame(seed=8, n=120, x1_shift=0.9)
    # Inject a high-precision numeric row-level canary that must never be exported verbatim.
    num_canary = "1.234567891234"
    curr = curr.copy()
    curr.loc[0, "x1"] = float(num_canary)

    cfg = Config(seed=42)
    r1 = compare_dataframes(base, curr, cfg, window_name="det_test")
    r2 = compare_dataframes(base, curr, cfg, window_name="det_test")

    j1, j2 = render_json(r1), render_json(r2)
    m1, m2 = render_markdown(r1), render_markdown(r2)
    h1, h2 = render_html(r1), render_html(r2)

    assert j1 == j2
    assert m1 == m2
    assert h1 == h2

    parsed = json.loads(j1)
    assert parsed["manifest"]["source_rows_exported"] is False
    assert num_canary not in j1
    assert num_canary not in m1
    assert num_canary not in h1

    # Self-contained offline HTML: no external http(s) script/link/img assets
    assert "http://" not in h1
    assert "https://" not in h1
    assert "<svg" in h1
    assert pd.notna(curr.loc[0, "x1"])


def _report_with_features(n_features: int, *, unavailable: bool = False) -> ComparisonReport:
    base = make_synthetic_frame(seed=7, n=60)
    curr = make_synthetic_frame(seed=8, n=60, x1_shift=0.9)
    for i in range(n_features - 3 - int(unavailable)):
        base[f"extra_{i}"] = pd.Series(range(60), dtype="float64") + i
        curr[f"extra_{i}"] = base[f"extra_{i}"] + i + 1
    if unavailable:
        base["unavailable"] = float("nan")
        curr["unavailable"] = float("nan")
    return compare_dataframes(base, curr, Config(seed=42), window_name="chart_limit")


@pytest.mark.parametrize("n_features", [5, 6, 8])
def test_distribution_chart_truncation_is_disclosed(n_features: int) -> None:
    report = _report_with_features(n_features)
    assert len(report.ranked_features) == n_features
    html = render_html(report)
    shown = min(n_features, 6)
    section = html.split("Before / After Feature Distributions", 1)[1].split(
        "Missingness Shift Signal", 1
    )[0]
    assert f"(Top {shown})</h2>" in section
    assert section.count('<svg class="chart-svg"') == shown
    message = f"Showing top {shown} of {n_features} features; see the feature table or JSON report for remaining features."
    if n_features > 6:
        assert message in section
    else:
        assert "see the feature table or JSON report for remaining features" not in section


def test_chart_truncation_distinguishes_unavailable_distributions() -> None:
    report = _report_with_features(8, unavailable=True)
    assert len(report.ranked_features) == 8
    html = render_html(report)
    section = html.split("Before / After Feature Distributions", 1)[1].split(
        "Missingness Shift Signal", 1
    )[0]
    plotted = section.count('<svg class="chart-svg"')
    assert "Showing top 6 of 8 features" in section
    assert f"({plotted} of 7 available distributions plotted)" in section
