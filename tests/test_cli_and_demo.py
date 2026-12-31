"""End-to-end CLI and deterministic synthetic demo tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from driftquarry.cli import EXIT_ALERT, EXIT_ERROR, EXIT_OK
from tests.conftest import make_synthetic_frame


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    return subprocess.run(
        [sys.executable, "-m", "driftquarry", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_compare_exit_codes_and_formats(tmp_path: Path) -> None:
    base_csv = tmp_path / "base.csv"
    stable_csv = tmp_path / "stable.csv"
    drift_csv = tmp_path / "drift.csv"

    make_synthetic_frame(seed=1, n=300).to_csv(base_csv, index=False)
    make_synthetic_frame(seed=2, n=300).to_csv(stable_csv, index=False)
    make_synthetic_frame(seed=3, n=300, x1_shift=1.3).to_csv(drift_csv, index=False)

    # Stable -> exit 0, JSON valid
    res_ok = _run_cli(["compare", "--baseline", str(base_csv), "--current", str(stable_csv), "--format", "json"])
    assert res_ok.returncode == EXIT_OK, res_ok.stderr
    payload = json.loads(res_ok.stdout)
    assert payload["alert_triggered"] is False

    # Drift -> exit 2, HTML and Markdown generated
    html_out = tmp_path / "report.html"
    res_alert = _run_cli(
        [
            "compare",
            "--baseline",
            str(base_csv),
            "--current",
            str(drift_csv),
            "--format",
            "html",
            "--out",
            str(html_out),
        ]
    )
    assert res_alert.returncode == EXIT_ALERT, res_alert.stderr
    html_text = html_out.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    res_md = _run_cli(
        ["compare", "--baseline", str(base_csv), "--current", str(drift_csv), "--format", "markdown"]
    )
    assert res_md.returncode == EXIT_ALERT
    assert "# DriftQuarry Report" in res_md.stdout

    # Malformed / missing input -> exit 1
    bad_pkl = tmp_path / "bad.pkl"
    bad_pkl.write_bytes(b"fake")
    res_err = _run_cli(["compare", "--baseline", str(bad_pkl), "--current", str(stable_csv)])
    assert res_err.returncode == EXIT_ERROR
    assert "error:" in res_err.stderr.lower()


def test_cli_demo_end_to_end_and_determinism(tmp_path: Path) -> None:
    out1 = tmp_path / "demo1"
    out2 = tmp_path / "demo2"

    r1 = _run_cli(["demo", "--out-dir", str(out1), "--seed", "20260101"])
    r2 = _run_cli(["demo", "--out-dir", str(out2), "--seed", "20260101"])
    assert r1.returncode == EXIT_OK, r1.stderr
    assert r2.returncode == EXIT_OK, r2.stderr

    # Determinism check on generated JSON, Markdown, HTML reports
    for rel in (
        "reports/observatory_report.json",
        "reports/observatory_report.md",
        "reports/observatory_report.html",
        "reports/experiment_summary.json",
    ):
        assert (out1 / rel).read_text(encoding="utf-8") == (out2 / rel).read_text(encoding="utf-8")

    summary = json.loads((out1 / "reports/experiment_summary.json").read_text(encoding="utf-8"))
    assert summary["thresholds_tuned_on_test"] is False
    assert summary["n_stable_windows"] == 2
    assert summary["label_unavailable_handled"] == 1
    assert summary["injected_drift_detected"] >= 2
    assert summary["injected_perf_detected"] == 1
