"""Command-line interface for DriftQuarry.

Exit codes:
  0  No confirmed drift/missingness/performance alert (includes ok / warning / insufficient_data).
  1  Data, schema, bounds, config, or file error.
  2  One or more confirmed drift, missingness, or performance alerts triggered.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from driftquarry import __version__
from driftquarry.config import ConfigError, load_config
from driftquarry.demo import run_demo
from driftquarry.pipeline import compare_csv_files
from driftquarry.reporting import render_html, render_json, render_markdown
from driftquarry.validation import DataValidationError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ALERT = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="driftquarry",
        description=(
            "DriftQuarry: evidence-driven, local-first model & data drift observatory.\n"
            "Exit codes: 0 = no alert, 1 = data/config error, 2 = confirmed alert triggered."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"driftquarry {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    cmp_p = sub.add_parser(
        "compare",
        help="Compare baseline CSV against incoming current CSV.",
        description=(
            "Compare baseline and current CSV windows with validation, BH FDR correction, "
            "effect-size thresholds, and optional bootstrap performance evaluation.\n"
            "Exit codes: 0 = no alert, 1 = data/schema/config error, 2 = alert triggered."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cmp_p.add_argument("--baseline", type=Path, required=True, help="Path to baseline CSV file.")
    cmp_p.add_argument("--current", type=Path, required=True, help="Path to current CSV file.")
    cmp_p.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    cmp_p.add_argument(
        "--format",
        choices=("json", "html", "markdown"),
        default="json",
        help="Output report format (default: json).",
    )
    cmp_p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output file path (if omitted, prints report to stdout).",
    )
    cmp_p.add_argument(
        "--window-name",
        type=str,
        default=None,
        help="Optional label for the incoming window in reports.",
    )

    demo_p = sub.add_parser(
        "demo",
        help="Run deterministic synthetic experiments and generate sample reports.",
    )
    demo_p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where synthetic CSVs, config, and reports will be written.",
    )
    demo_p.add_argument(
        "--seed",
        type=int,
        default=20260101,
        help="Deterministic RNG seed (default: 20260101).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "compare":
            config = load_config(args.config)
            report = compare_csv_files(
                args.baseline,
                args.current,
                config,
                window_name=args.window_name,
            )
            if args.format == "json":
                rendered = render_json(report)
            elif args.format == "html":
                rendered = render_html(report)
            else:
                rendered = render_markdown(report)

            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)

            return EXIT_ALERT if report.alert_triggered else EXIT_OK

        if args.command == "demo":
            if args.seed < 0 or args.seed > 2**32 - 1:
                raise ConfigError(f"Seed must be in [0, {2**32 - 1}], got {args.seed}.")
            summary = run_demo(args.out_dir, seed=args.seed)
            sys.stdout.write(
                f"DriftQuarry demo complete (seed={summary['seed']}) -> {args.out_dir}\n"
                f"  Stable false positives (drift): "
                f"{summary['stable_drift_false_positives']}/{summary['n_stable_windows']}\n"
                f"  Stable false positives (perf):  "
                f"{summary['stable_perf_false_positives']}/{summary['n_stable_windows']}\n"
                f"  Injected drift detected:        "
                f"{summary['injected_drift_detected']}/{summary['n_injected_drift_windows']}\n"
                f"  Injected missingness detected:  "
                f"{summary['injected_missingness_detected']}/{summary['n_injected_missingness_windows']}\n"
                f"  Injected perf drop detected:    "
                f"{summary['injected_perf_detected']}/{summary['n_injected_perf_windows']}\n"
                f"  Label-unavailable handled:      "
                f"{summary['label_unavailable_handled']}/{summary['n_label_unavailable_windows']}\n"
            )
            return EXIT_OK

        parser.error(f"Unknown command: {args.command}")
        return EXIT_ERROR  # unreachable

    except (ConfigError, DataValidationError) as exc:
        sys.stderr.write(f"driftquarry error: {exc}\n")
        return EXIT_ERROR
    except OSError as exc:
        sys.stderr.write(f"driftquarry I/O error: {exc}\n")
        return EXIT_ERROR
