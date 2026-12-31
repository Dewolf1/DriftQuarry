"""Tests for report determinism, privacy (no source rows), and offline HTML."""

from __future__ import annotations

import json

import pandas as pd

from driftquarry.config import Config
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
