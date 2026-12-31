"""Deterministic JSON, Markdown, and offline self-contained HTML+SVG reporting."""

from __future__ import annotations

import html
import json
from typing import Any

from driftquarry.models import (
    ComparisonReport,
    FeatureDriftReport,
    MultiWindowReport,
    PerformanceSummary,
    WindowOutcomeSummary,
)

# Colorblind-safe, clean slate/teal/amber/crimson palette
_COL_BASE = "#3b6e8c"   # muted steel blue
_COL_CURR = "#d97706"   # warm amber
_COL_OK = "#15803d"     # forest green
_COL_WARN = "#b45309"   # dark amber
_COL_ALERT = "#b91c1c"  # crimson
_COL_MUTED = "#64748b"  # slate
_COL_GRID = "#e2e8f0"
_COL_TEXT = "#0f172a"


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.{digits}f}%"


def _esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _status_badge(status: str) -> str:
    low = status.lower()
    if low in {"alert", "drift_detected", "drift_detected_effect_only", "missingness_shift_detected"}:
        cls = "badge-alert"
    elif low in {"warning", "effect_only_not_significant"}:
        cls = "badge-warn"
    elif low in {"ok", "stable", "constant_stable", "significant_negligible_effect"}:
        cls = "badge-ok"
    else:
        cls = "badge-muted"
    return f'<span class="badge {cls}">{_esc(status.replace("_", " "))}</span>'


def render_json(report: ComparisonReport | MultiWindowReport) -> str:
    """Render deterministic JSON (sorted keys, finite values, no source rows)."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: ComparisonReport) -> str:
    """Render concise Markdown comparison report."""
    lines: list[str] = [
        f"# DriftQuarry Report — `{report.window_name}`",
        "",
        f"- **Overall Status**: `{report.overall_status.upper()}`",
        f"- **Alert Triggered**: `{report.alert_triggered}` "
        f"(data_drift={report.data_drift_alert}, "
        f"missingness={report.missingness_alert}, "
        f"performance={report.performance_alert})",
        f"- **Samples**: baseline={report.manifest.baseline_rows}, "
        f"current={report.manifest.current_rows}",
        f"- **BH FDR**: alpha={report.bh_summary.alpha}, "
        f"tests={report.bh_summary.n_tests_included}, "
        f"rejected={report.bh_summary.n_rejected}",
        f"- **Seed**: `{report.manifest.seed}` | "
        f"**Source rows exported**: `{report.manifest.source_rows_exported}`",
        "",
        "## Summary",
        "",
        report.narrative_summary,
        "",
    ]

    if report.alert_reasons:
        lines.append("## Alert Reasons")
        lines.append("")
        for reason in report.alert_reasons:
            lines.append(f"- {reason}")
        lines.append("")

    lines.extend(
        [
            "## Ranked Feature Changes",
            "",
            "| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for f in report.ranked_features:
        psi_s = (
            f"{f.numeric.psi.value:.3f} ({f.numeric.psi.tier})"
            if f.numeric and f.numeric.psi.value is not None
            else "n/a"
        )
        lines.append(
            f"| {f.rank} | `{f.feature}` | {f.feature_type} | {f.primary_metric} | "
            f"{_fmt(f.primary_effect_size)} | {psi_s} | {_fmt_p(f.raw_p_value)} | "
            f"{_fmt_p(f.adj_p_value)} | {f.missingness.delta:+.1%} | "
            f"{f.sample_size_baseline}/{f.sample_size_current} | `{f.status}` | "
            f"{f.alert_reason.replace('|', '/')} |"
        )
    lines.append("")

    lines.append("## Performance Comparison")
    lines.append("")
    if not report.performance.available:
        lines.append(f"Unavailable: {report.performance.reason}")
        lines.append("")
    else:
        lines.append(
            f"Baseline labeled n={report.performance.baseline.n_valid_predictions}, "
            f"Current labeled n={report.performance.current.n_valid_predictions} "
            f"(bootstrap={report.performance.current.n_bootstrap}, "
            f"CI={int(report.performance.current.ci_level * 100)}%)."
        )
        lines.append("")
        lines.append("| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |")
        lines.append("|---|---:|---:|---:|---|---|---|")
        for mname in ("macro_f1", "accuracy", "precision", "recall", "roc_auc", "brier_score"):
            d = report.performance.deltas.get(mname)
            if d is None:
                continue
            ci_s = (
                f"[{d.ci_low:+.3f}, {d.ci_high:+.3f}]"
                if d.ci_low is not None and d.ci_high is not None
                else "n/a"
            )
            lines.append(
                f"| `{mname}` | {_fmt(d.baseline)} | {_fmt(d.current)} | "
                f"{f'{d.delta:+.3f}' if d.delta is not None else 'n/a'} | {ci_s} | "
                f"{'YES' if d.alert else 'no'} | {d.reason.replace('|', '/')} |"
            )
        lines.append("")
        lines.append(f"**Interpretation**: {report.performance.interpretation}")
        lines.append("")

    if report.validation.issues:
        lines.append("## Validation Notes")
        lines.append("")
        for issue in report.validation.issues:
            col_tag = f" (`{issue.column}`)" if issue.column else ""
            lines.append(f"- **[{issue.severity}]** `{issue.code}`{col_tag}: {issue.message}")
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    lines.append("## Manifest")
    lines.append("")
    lines.append(f"- Baseline: `{report.manifest.baseline_name}` (`{report.manifest.baseline_sha256[:16]}…`)")
    lines.append(f"- Current: `{report.manifest.current_name}` (`{report.manifest.current_sha256[:16]}…`)")
    lines.append(f"- Config SHA-256: `{report.manifest.config_sha256[:16]}…`")
    lines.append(f"- DriftQuarry `{report.tool_version}` / Python `{report.manifest.python_version}`")
    lines.append("")
    return "\n".join(lines)


def render_multi_window_markdown(report: MultiWindowReport) -> str:
    """Render concise multi-window Markdown observatory summary."""
    lines = [
        f"# {report.title}",
        "",
        f"- **Seed**: `{report.seed}`",
        f"- **Baseline**: `{report.baseline_info.get('name', 'baseline')}` "
        f"(n={report.baseline_info.get('rows', 0)}, "
        f"features={report.baseline_info.get('feature_count', 0)})",
        f"- **Windows evaluated**: {len(report.window_outcomes)}",
        "- **Source rows exported**: `false`",
        "",
        "## Window Outcomes",
        "",
        "| Window | Scenario | Status | Drift | Miss Δ | Perf Alert | Max KS | Max JS | Max Miss Δ | Macro-F1 (Base→Curr) | Brier | ROC AUC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for o in report.window_outcomes:
        f1_str = (
            f"{_fmt(o.baseline_macro_f1)} → {_fmt(o.current_macro_f1)}"
            if o.current_macro_f1 is not None
            else "unavailable"
        )
        lines.append(
            f"| `{o.window_name}` | {o.latent_scenario or 'n/a'} | `{o.overall_status}` | "
            f"{'ALERT' if o.data_drift_alert else 'ok'} | "
            f"{'ALERT' if o.missingness_alert else 'ok'} | "
            f"{'ALERT' if o.performance_alert else ('n/a' if o.n_labeled_current == 0 else 'ok')} | "
            f"{_fmt(o.max_numeric_ks)} | {_fmt(o.max_categorical_js)} | "
            f"{_fmt_pct(o.max_missingness_delta)} | {f1_str} | "
            f"{_fmt(o.current_brier)} | {_fmt(o.current_roc_auc)} |"
        )
    lines.append("")

    if report.experiment_evaluation:
        ev = report.experiment_evaluation
        lines.extend(
            [
                "## Synthetic Benchmark Evaluation",
                "",
                f"- **Stable windows false-positive rate (data drift)**: "
                f"{ev.get('stable_drift_false_positives', 0)}/{ev.get('n_stable_windows', 0)}",
                f"- **Stable windows false-positive rate (performance)**: "
                f"{ev.get('stable_perf_false_positives', 0)}/{ev.get('n_stable_windows', 0)}",
                f"- **Injected drift windows detected**: "
                f"{ev.get('injected_drift_detected', 0)}/{ev.get('n_injected_drift_windows', 0)}",
                f"- **Injected performance-drop windows detected**: "
                f"{ev.get('injected_perf_detected', 0)}/{ev.get('n_injected_perf_windows', 0)}",
                f"- **Label-unavailable windows handled safely**: "
                f"{ev.get('label_unavailable_handled', 0)}/{ev.get('n_label_unavailable_windows', 0)}",
                "",
            ]
        )

    lines.append("## Limitations")
    lines.append("")
    for lim in report.limitations:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


# ---------- Pure Inline SVG Chart Builders ----------


def _svg_ranked_effects(features: list[FeatureDriftReport], ks_thr: float, js_thr: float, max_n: int = 12) -> str:
    items = features[:max_n]
    if not items:
        return '<p class="muted">No features available.</p>'
    row_h = 28
    pad_l = 165
    pad_r = 70
    pad_t = 28
    pad_b = 28
    chart_w = 400
    w = pad_l + chart_w + pad_r
    h = pad_t + len(items) * row_h + pad_b

    max_val = max(
        [f.primary_effect_size or 0.0 for f in items] + [ks_thr, js_thr, 0.35]
    )
    max_val = min(1.0, max_val * 1.15)

    def sx(v: float) -> float:
        return pad_l + (max(0.0, min(v, max_val)) / max_val) * chart_w

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Ranked feature drift effect sizes">',
        f'<text x="{pad_l}" y="16" font-size="11" fill="{_COL_MUTED}">Primary Effect Size (KS D for numeric, JS distance for categorical)</text>',
    ]
    # Grid ticks
    for tick in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        if tick > max_val:
            continue
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" stroke="{_COL_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{h - 10}" font-size="10" fill="{_COL_MUTED}" text-anchor="middle">{tick:.2f}</text>'
        )

    # Threshold line (KS/JS)
    if ks_thr == js_thr:
        tx = sx(ks_thr)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t - 4}" x2="{tx:.1f}" y2="{h - pad_b}" '
            f'stroke="{_COL_ALERT}" stroke-width="1.5" stroke-dasharray="4,3"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t - 7}" font-size="9" fill="{_COL_ALERT}" text-anchor="middle">thr {ks_thr:.2f}</text>'
        )
    else:
        for label, thr, col in (("KS", ks_thr, _COL_ALERT), ("JS", js_thr, _COL_WARN)):
            tx = sx(thr)
            parts.append(
                f'<line x1="{tx:.1f}" y1="{pad_t - 4}" x2="{tx:.1f}" y2="{h - pad_b}" '
                f'stroke="{col}" stroke-width="1.3" stroke-dasharray="4,3"/>'
            )
            parts.append(
                f'<text x="{tx:.1f}" y="{pad_t - 7}" font-size="9" fill="{col}" text-anchor="middle">{label} {thr:.2f}</text>'
            )

    for idx, f in enumerate(items):
        y = pad_t + idx * row_h
        val = f.primary_effect_size
        color = (
            _COL_ALERT
            if f.alert
            else (_COL_WARN if f.status == "effect_only_not_significant" else _COL_BASE)
        )
        tag = "N" if f.feature_type == "numeric" else "C"
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 17}" font-size="11" fill="{_COL_TEXT}" text-anchor="end">'
            f'{_esc(f.feature[:20])} ({tag})</text>'
        )
        if val is not None:
            bw = max(2.0, sx(val) - pad_l)
            parts.append(
                f'<rect x="{pad_l}" y="{y + 6}" width="{bw:.1f}" height="15" rx="3" fill="{color}" fill-opacity="0.88"/>'
            )
            parts.append(
                f'<text x="{pad_l + bw + 6:.1f}" y="{y + 17}" font-size="10" fill="{_COL_TEXT}">'
                f'{val:.3f}</text>'
            )
        else:
            parts.append(
                f'<text x="{pad_l + 6}" y="{y + 17}" font-size="10" fill="{_COL_MUTED}">n/a ({_esc(f.status)})</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_numeric_histogram(f: FeatureDriftReport) -> str:
    if f.numeric is None or f.numeric.histogram is None:
        return '<p class="muted">No finite numeric distribution available.</p>'
    hist = f.numeric.histogram
    n_bins = len(hist.baseline_density)
    if n_bins == 0:
        return '<p class="muted">Empty histogram.</p>'
    w, h = 340, 175
    pad_l, pad_r, pad_t, pad_b = 38, 12, 24, 30
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    max_d = max(max(hist.baseline_density, default=0.0), max(hist.current_density, default=0.0), 0.05)
    max_d *= 1.12
    slot = cw / float(n_bins)
    bar_w = max(1.5, slot * 0.85)

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Distribution for {_esc(f.feature)}">',
        f'<text x="{pad_l}" y="14" font-size="11" font-weight="600" fill="{_COL_TEXT}">{_esc(f.feature)}</text>',
        f'<text x="{w - pad_r}" y="14" font-size="9.5" fill="{_COL_MUTED}" text-anchor="end">KS={_fmt(f.numeric.ks_statistic)} | PSI={_fmt(f.numeric.psi.value)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{w - pad_r}" y2="{pad_t + ch}" stroke="{_COL_MUTED}" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" stroke="{_COL_GRID}" stroke-width="1"/>',
    ]
    for i in range(n_bins):
        x = pad_l + i * slot + (slot - bar_w) / 2.0
        bh_b = (hist.baseline_density[i] / max_d) * ch
        bh_c = (hist.current_density[i] / max_d) * ch
        parts.append(
            f'<rect x="{x:.1f}" y="{pad_t + ch - bh_b:.1f}" width="{bar_w:.1f}" height="{bh_b:.1f}" '
            f'fill="{_COL_BASE}" fill-opacity="0.50"/>'
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{pad_t + ch - bh_c:.1f}" width="{bar_w:.1f}" height="{bh_c:.1f}" '
            f'fill="{_COL_CURR}" fill-opacity="0.48" stroke="{_COL_CURR}" stroke-width="0.6"/>'
        )
    lo = hist.bin_edges[0]
    mid = hist.bin_edges[len(hist.bin_edges) // 2]
    hi = hist.bin_edges[-1]
    parts.append(f'<text x="{pad_l}" y="{h - 10}" font-size="9.5" fill="{_COL_MUTED}">{lo:.2g}</text>')
    parts.append(f'<text x="{pad_l + cw / 2:.1f}" y="{h - 10}" font-size="9.5" fill="{_COL_MUTED}" text-anchor="middle">{mid:.2g}</text>')
    parts.append(f'<text x="{w - pad_r}" y="{h - 10}" font-size="9.5" fill="{_COL_MUTED}" text-anchor="end">{hi:.2g}</text>')
    parts.append(f'<text x="{pad_l - 4}" y="{pad_t + 8}" font-size="9" fill="{_COL_MUTED}" text-anchor="end">{max_d:.0%}</text>')
    parts.append(f'<text x="{pad_l - 4}" y="{pad_t + ch}" font-size="9" fill="{_COL_MUTED}" text-anchor="end">0%</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_categorical_bars(f: FeatureDriftReport) -> str:
    if f.categorical is None or f.categorical.distribution is None:
        return '<p class="muted">No observed categorical distribution available.</p>'
    dist = f.categorical.distribution
    n = len(dist.categories)
    if n == 0:
        return '<p class="muted">Empty distribution.</p>'
    w, h = 340, 175
    pad_l, pad_r, pad_t, pad_b = 38, 12, 24, 38
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    max_p = max(max(dist.baseline_props, default=0.0), max(dist.current_props, default=0.0), 0.1)
    max_p *= 1.15
    slot = cw / float(n)
    bar_w = max(3.0, slot * 0.36)

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Category shift for {_esc(f.feature)}">',
        f'<text x="{pad_l}" y="14" font-size="11" font-weight="600" fill="{_COL_TEXT}">{_esc(f.feature)}</text>',
        f'<text x="{w - pad_r}" y="14" font-size="9.5" fill="{_COL_MUTED}" text-anchor="end">JS={_fmt(f.categorical.js_distance)} | TVD={_fmt(f.categorical.total_variation)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{w - pad_r}" y2="{pad_t + ch}" stroke="{_COL_MUTED}" stroke-width="1"/>',
    ]
    unseen_set = set(f.categorical.unseen_categories)
    for i, cat in enumerate(dist.categories):
        cx = pad_l + i * slot + slot / 2.0
        bh_b = (dist.baseline_props[i] / max_p) * ch
        bh_c = (dist.current_props[i] / max_p) * ch
        parts.append(
            f'<rect x="{cx - bar_w - 1:.1f}" y="{pad_t + ch - bh_b:.1f}" width="{bar_w:.1f}" height="{bh_b:.1f}" fill="{_COL_BASE}" fill-opacity="0.88"/>'
        )
        parts.append(
            f'<rect x="{cx + 1:.1f}" y="{pad_t + ch - bh_c:.1f}" width="{bar_w:.1f}" height="{bh_c:.1f}" fill="{_COL_CURR}" fill-opacity="0.88"/>'
        )
        lbl = cat[:9] + ("*" if cat in unseen_set else "")
        parts.append(
            f'<text x="{cx:.1f}" y="{h - 18}" font-size="8.5" fill="{_COL_ALERT if cat in unseen_set else _COL_MUTED}" text-anchor="middle">{_esc(lbl)}</text>'
        )
    parts.append(f'<text x="{pad_l - 4}" y="{pad_t + 8}" font-size="9" fill="{_COL_MUTED}" text-anchor="end">{max_p:.0%}</text>')
    if unseen_set:
        parts.append(
            f'<text x="{w - pad_r}" y="{h - 5}" font-size="8.5" fill="{_COL_ALERT}" text-anchor="end">* unseen in baseline</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_missingness(features: list[FeatureDriftReport], thr: float) -> str:
    row_h = 26
    pad_l, pad_r, pad_t, pad_b = 155, 65, 24, 24
    cw = 380
    w = pad_l + cw + pad_r
    h = pad_t + max(1, len(features)) * row_h + pad_b
    max_r = max(
        [max(f.missingness.rate_baseline, f.missingness.rate_current) for f in features]
        + [0.20, thr * 2]
    )
    max_r = min(1.0, max_r * 1.15)

    def sx(v: float) -> float:
        return pad_l + (max(0.0, min(v, max_r)) / max_r) * cw

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Missingness rates baseline vs current">',
        f'<text x="{pad_l}" y="14" font-size="11" fill="{_COL_MUTED}">Missing Rate: Baseline (blue) vs Current (amber)</text>',
    ]
    for tick in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        if tick > max_r:
            continue
        x = sx(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" stroke="{_COL_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{h - 8}" font-size="9.5" fill="{_COL_MUTED}" text-anchor="middle">{tick:.0%}</text>')

    for idx, f in enumerate(features):
        y = pad_t + idx * row_h
        mb = f.missingness.rate_baseline
        mc = f.missingness.rate_current
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 15}" font-size="11" fill="{_COL_TEXT}" text-anchor="end">{_esc(f.feature[:20])}</text>'
        )
        parts.append(f'<rect x="{pad_l}" y="{y + 4}" width="{max(1.5, sx(mb) - pad_l):.1f}" height="7" rx="2" fill="{_COL_BASE}"/>')
        c_col = _COL_ALERT if f.missingness.alert else _COL_CURR
        parts.append(f'<rect x="{pad_l}" y="{y + 13}" width="{max(1.5, sx(mc) - pad_l):.1f}" height="7" rx="2" fill="{c_col}"/>')
        parts.append(
            f'<text x="{pad_l + cw + 6}" y="{y + 15}" font-size="10" fill="{c_col if f.missingness.alert else _COL_MUTED}">{f.missingness.delta:+.1%}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_performance_trend(outcomes: list[WindowOutcomeSummary]) -> str:
    n = len(outcomes)
    if n == 0:
        return ""
    w, h = 760, 230
    pad_l, pad_r, pad_t, pad_b = 54, 24, 28, 56
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b

    base_f1 = next((o.baseline_macro_f1 for o in outcomes if o.baseline_macro_f1 is not None), None)
    vals: list[float] = []
    if base_f1 is not None:
        vals.append(base_f1)
    for o in outcomes:
        if o.current_macro_f1 is not None:
            vals.append(o.current_macro_f1)
        if o.current_macro_f1_ci[0] is not None:
            vals.append(o.current_macro_f1_ci[0])
        if o.current_macro_f1_ci[1] is not None:
            vals.append(o.current_macro_f1_ci[1])
    y_min = max(0.0, (min(vals) - 0.08) if vals else 0.0)
    y_max = min(1.0, (max(vals) + 0.06) if vals else 1.0)
    if y_max - y_min < 0.2:
        y_min = max(0.0, y_min - 0.1)
        y_max = min(1.0, y_max + 0.1)

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * ch

    def sx(i: int) -> float:
        if n == 1:
            return pad_l + cw / 2.0
        return pad_l + (i + 0.5) * (cw / float(n))

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Macro-F1 trend across windows with bootstrap confidence intervals">',
        f'<text x="{pad_l}" y="16" font-size="11.5" font-weight="600" fill="{_COL_TEXT}">Macro-F1 Across Windows (with 95% bootstrap CI)</text>',
    ]
    for step in range(5):
        val = y_min + (y_max - y_min) * step / 4.0
        y = sy(val)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="{_COL_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="10" fill="{_COL_MUTED}" text-anchor="end">{val:.2f}</text>')

    if base_f1 is not None:
        by = sy(base_f1)
        parts.append(
            f'<line x1="{pad_l}" y1="{by:.1f}" x2="{w - pad_r}" y2="{by:.1f}" stroke="{_COL_BASE}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="{w - pad_r}" y="{by - 5:.1f}" font-size="9.5" fill="{_COL_BASE}" text-anchor="end">Baseline {base_f1:.3f}</text>'
        )

    line_pts: list[str] = []
    for i, o in enumerate(outcomes):
        x = sx(i)
        parts.append(
            f'<text x="{x:.1f}" y="{h - 24}" font-size="9.5" fill="{_COL_TEXT}" text-anchor="middle">{_esc(o.window_name[:18])}</text>'
        )
        if o.latent_scenario:
            parts.append(
                f'<text x="{x:.1f}" y="{h - 11}" font-size="8.5" fill="{_COL_MUTED}" text-anchor="middle">{_esc(o.latent_scenario[:18])}</text>'
            )
        if o.current_macro_f1 is None:
            parts.append(
                f'<text x="{x:.1f}" y="{pad_t + ch / 2:.1f}" font-size="9.5" fill="{_COL_MUTED}" text-anchor="middle">no labels</text>'
            )
            continue
        y = sy(o.current_macro_f1)
        line_pts.append(f"{x:.1f},{y:.1f}")
        ci_lo, ci_hi = o.current_macro_f1_ci
        col = _COL_ALERT if o.performance_alert else _COL_OK
        if ci_lo is not None and ci_hi is not None:
            ylo, yhi = sy(ci_lo), sy(ci_hi)
            parts.append(f'<line x1="{x:.1f}" y1="{ylo:.1f}" x2="{x:.1f}" y2="{yhi:.1f}" stroke="{col}" stroke-width="2"/>')
            parts.append(f'<line x1="{x - 5:.1f}" y1="{ylo:.1f}" x2="{x + 5:.1f}" y2="{ylo:.1f}" stroke="{col}" stroke-width="2"/>')
            parts.append(f'<line x1="{x - 5:.1f}" y1="{yhi:.1f}" x2="{x + 5:.1f}" y2="{yhi:.1f}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        parts.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" font-size="9.5" font-weight="600" fill="{col}" text-anchor="middle">{o.current_macro_f1:.3f}</text>')

    if len(line_pts) >= 2:
        parts.append(
            f'<polyline points="{" ".join(line_pts)}" fill="none" stroke="{_COL_MUTED}" stroke-width="1.3" stroke-opacity="0.6"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _html_confusion_matrix(summary: PerformanceSummary, title: str) -> str:
    if not summary.available or not summary.confusion_matrix or not summary.classes:
        return f'<div class="cm-box"><h4>{_esc(title)}</h4><p class="muted">Unavailable</p></div>'
    cm = summary.confusion_matrix
    max_cell = max(max(row) for row in cm) if cm else 1
    rows_html = []
    header = "<tr><th></th>" + "".join(f"<th>Pred {_esc(c)}</th>" for c in summary.classes) + "</tr>"
    for r_idx, cls in enumerate(summary.classes):
        row = cm[r_idx]
        row_sum = sum(row) or 1
        cells = [f"<th>True {_esc(cls)}</th>"]
        for val in row:
            alpha = 0.08 + 0.55 * (val / float(max(1, max_cell)))
            cells.append(
                f'<td style="background: rgba(59, 110, 140, {alpha:.2f});">'
                f"<strong>{val}</strong><br><span class=\"tiny\">{val / row_sum:.0%}</span></td>"
            )
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<div class="cm-box"><h4>{_esc(title)} (n={summary.n_valid_predictions})</h4>'
        f'<table class="cm-table">{header}{"".join(rows_html)}</table></div>'
    )


_BASE_CSS = """
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --accent: #3b6e8c;
}
* { box-sizing: border-box; }
body {
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  margin: 0;
  padding: 24px;
  line-height: 1.5;
}
.container { max-width: 1180px; margin: 0 auto; }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; border-bottom: 2px solid var(--border); padding-bottom: 12px; margin-bottom: 20px; }
header h1 { margin: 0; font-size: 1.55rem; letter-spacing: -0.02em; }
.subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
.card h2 { margin: 0 0 12px 0; font-size: 1.1rem; }
.card h3 { margin: 14px 0 8px 0; font-size: 0.98rem; color: var(--text); }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
.kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; white-space: nowrap; }
.badge-ok { background: #dcfce7; color: #166534; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-alert { background: #fee2e2; color: #991b1b; }
.badge-muted { background: #e2e8f0; color: #475569; }
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { background: #f1f5f9; font-weight: 600; color: #334155; font-size: 0.8rem; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; }
.chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.chart-box { border: 1px solid var(--border); border-radius: 8px; padding: 8px; background: #fff; }
.chart-svg { width: 100%; height: auto; display: block; }
.legend { display: flex; gap: 14px; font-size: 0.8rem; color: var(--muted); margin-bottom: 10px; }
.swatch { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
.alert-list { margin: 8px 0 0 0; padding-left: 18px; font-size: 0.88rem; }
.alert-list li { margin-bottom: 4px; }
.cm-grid { display: flex; flex-wrap: wrap; gap: 20px; margin-top: 12px; }
.cm-box h4 { margin: 0 0 6px 0; font-size: 0.88rem; }
.cm-table { width: auto; border: 1px solid var(--border); }
.cm-table th, .cm-table td { text-align: center; padding: 8px 14px; border: 1px solid var(--border); }
.tiny { font-size: 0.72rem; color: #334155; }
.muted { color: var(--muted); font-size: 0.86rem; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
footer { text-align: center; color: var(--muted); font-size: 0.78rem; margin-top: 24px; }
"""


def _has_distribution(f: FeatureDriftReport) -> bool:
    if f.feature_type == "numeric":
        hist = f.numeric.histogram if f.numeric is not None else None
        return hist is not None and bool(hist.baseline_density)
    dist = f.categorical.distribution if f.categorical is not None else None
    return dist is not None and bool(dist.categories)


def _render_window_body(report: ComparisonReport, top_k_charts: int = 6) -> str:
    n_feat_alerts = sum(1 for f in report.ranked_features if f.alert)
    n_miss_alerts = sum(1 for f in report.ranked_features if f.missingness.alert)
    f1_base = report.performance.baseline.metrics.get("macro_f1") if report.performance.available else None
    f1_curr = report.performance.current.metrics.get("macro_f1") if report.performance.available else None
    f1_text = (
        f"{_fmt(f1_base.value if f1_base else None)} → {_fmt(f1_curr.value if f1_curr else None)}"
        if report.performance.available
        else "Unavailable"
    )
    f1_sub = (
        f"delta {_fmt(report.performance.deltas['macro_f1'].delta)}"
        if report.performance.available and "macro_f1" in report.performance.deltas and report.performance.deltas["macro_f1"].delta is not None
        else report.performance.reason[:60]
    )

    alert_html = ""
    if report.alert_reasons:
        items = "".join(f"<li>{_esc(r)}</li>" for r in report.alert_reasons)
        alert_html = f'<div class="card"><h2>Alert Reasons</h2><ul class="alert-list">{items}</ul></div>'

    feat_rows = []
    for f in report.ranked_features:
        psi_cell = (
            f"{f.numeric.psi.value:.3f} <span class=\"muted\">({f.numeric.psi.tier})</span>"
            if f.numeric and f.numeric.psi.value is not None
            else '<span class="muted">n/a</span>'
        )
        feat_rows.append(
            f"<tr>"
            f'<td class="num">{f.rank}</td>'
            f'<td><strong class="mono">{_esc(f.feature)}</strong></td>'
            f"<td>{_esc(f.feature_type)}</td>"
            f'<td class="num mono">{_fmt(f.primary_effect_size)} <span class="muted">({"KS" if f.feature_type == "numeric" else "JS"})</span></td>'
            f'<td class="num mono">{psi_cell}</td>'
            f'<td class="num mono">{_fmt_p(f.raw_p_value)}</td>'
            f'<td class="num mono">{_fmt_p(f.adj_p_value)}</td>'
            f'<td class="num mono">{f.missingness.delta:+.1%}</td>'
            f'<td class="num mono">{f.sample_size_baseline}/{f.sample_size_current}</td>'
            f"<td>{_status_badge(f.status)}</td>"
            f"<td>{_esc(f.alert_reason)}</td>"
            f"</tr>"
        )

    dist_charts = []
    for f in report.ranked_features[:top_k_charts]:
        svg = _svg_numeric_histogram(f) if f.feature_type == "numeric" else _svg_categorical_bars(f)
        dist_charts.append(f'<div class="chart-box">{svg}</div>')

    dist_chart_note = ""
    n_features = len(report.ranked_features)
    if n_features > len(dist_charts):
        summary = f"Showing top {len(dist_charts)} of {n_features} features"
        # Some ranked features have no plottable distribution; preserve their
        # existing placeholder cards without counting them as actual plots.
        n_chartable = sum(_has_distribution(f) for f in report.ranked_features)
        if n_chartable != n_features:
            n_plotted = sum(_has_distribution(f) for f in report.ranked_features[:top_k_charts])
            summary += f" ({n_plotted} of {n_chartable} available distributions plotted)"
        dist_chart_note = (
            f'\n  <p class="muted">{summary}; see the feature table or JSON report '
            "for remaining features.</p>"
        )

    # Performance card
    if not report.performance.available:
        perf_html = (
            f'<div class="card"><h2>Model Performance</h2>'
            f'<p>{_status_badge("unavailable")} {_esc(report.performance.reason)}</p>'
            f'<p class="muted">{_esc(report.performance.interpretation)}</p></div>'
        )
    else:
        p_rows = []
        for mname in ("macro_f1", "accuracy", "precision", "recall", "roc_auc", "brier_score"):
            d = report.performance.deltas.get(mname)
            if d is None:
                continue
            ci_s = (
                f"[{d.ci_low:+.3f}, {d.ci_high:+.3f}]"
                if d.ci_low is not None and d.ci_high is not None
                else "n/a"
            )
            p_rows.append(
                f"<tr>"
                f'<td class="mono">{_esc(mname)}</td>'
                f'<td class="num mono">{_fmt(d.baseline)}</td>'
                f'<td class="num mono">{_fmt(d.current)}</td>'
                f'<td class="num mono">{f"{d.delta:+.3f}" if d.delta is not None else "n/a"}</td>'
                f'<td class="num mono">{ci_s}</td>'
                f"<td>{_status_badge('alert' if d.alert else ('ok' if d.status == 'ok' else d.status))}</td>"
                f"<td>{_esc(d.reason)}</td>"
                f"</tr>"
            )
        perf_html = (
            f'<div class="card"><h2>Model Performance</h2>'
            f'<p>{_esc(report.performance.interpretation)}</p>'
            f'<p class="muted">Labeled counts: baseline={report.performance.baseline.n_valid_predictions}, '
            f"current={report.performance.current.n_valid_predictions} | "
            f"bootstrap={report.performance.current.n_bootstrap} resamples, "
            f'{int(report.performance.current.ci_level * 100)}% percentile CI.</p>'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>Metric</th><th class="num">Baseline</th><th class="num">Current</th>'
            f'<th class="num">Delta</th><th class="num">Delta CI</th><th>Status</th><th>Reason</th>'
            f'</tr></thead><tbody>{"".join(p_rows)}</tbody></table></div>'
            f'<div class="cm-grid">'
            f'{_html_confusion_matrix(report.performance.baseline, "Baseline Confusion Matrix")}'
            f'{_html_confusion_matrix(report.performance.current, "Current Confusion Matrix")}'
            f"</div></div>"
        )

    issues_html = ""
    if report.validation.issues:
        items = "".join(
            f"<li>{_status_badge('warning' if i.severity == 'warning' else ('alert' if i.severity == 'error' else 'muted'))} "
            f'<span class="mono">{_esc(i.code)}</span>'
            f"{f' (<code>{_esc(i.column)}</code>)' if i.column else ''}: {_esc(i.message)}</li>"
            for i in report.validation.issues
        )
        issues_html = f'<div class="card"><h2>Validation Notes</h2><ul class="alert-list">{items}</ul></div>'

    lim_items = "".join(f"<li>{_esc(lim)}</li>" for lim in report.limitations)
    return f"""
<div class="kpi-grid">
  <div class="kpi">
    <div class="kpi-label">Overall Status</div>
    <div class="kpi-value">{_status_badge(report.overall_status)}</div>
    <div class="kpi-sub">BH alpha={report.bh_summary.alpha} ({report.bh_summary.n_tests_included} tests)</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Feature Drift Alerts</div>
    <div class="kpi-value">{n_feat_alerts} / {report.validation.feature_count}</div>
    <div class="kpi-sub">KS ≥ {report.config_summary.get("ks_threshold")} · JS ≥ {report.config_summary.get("js_threshold")}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Missingness Alerts</div>
    <div class="kpi-value">{n_miss_alerts}</div>
    <div class="kpi-sub">Threshold |Δ| ≥ {report.config_summary.get("missingness_threshold"):.0%}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Macro-F1</div>
    <div class="kpi-value">{_esc(f1_text)}</div>
    <div class="kpi-sub">{_esc(f1_sub)}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Window Rows</div>
    <div class="kpi-value">{report.manifest.baseline_rows} / {report.manifest.current_rows}</div>
    <div class="kpi-sub">Baseline / Current (no raw rows exported)</div>
  </div>
</div>

<div class="card">
  <h2>Evidence Summary</h2>
  <p>{_esc(report.narrative_summary)}</p>
</div>

{alert_html}

<div class="card">
  <h2>Ranked Feature Drift Overview</h2>
  {_svg_ranked_effects(report.ranked_features, float(report.config_summary.get("ks_threshold", 0.15)), float(report.config_summary.get("js_threshold", 0.15)))}
</div>

<div class="card">
  <h2>Feature Evidence Table</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th class="num">#</th><th>Feature</th><th>Type</th>
          <th class="num">Effect</th><th class="num">PSI</th>
          <th class="num">Raw p</th><th class="num">BH Adj p</th>
          <th class="num">Miss Δ</th><th class="num">n (B/C)</th>
          <th>Status</th><th>Alert Reason</th>
        </tr>
      </thead>
      <tbody>{"".join(feat_rows)}</tbody>
    </table>
  </div>
</div>

<div class="card">
  <h2>Before / After Feature Distributions (Top {len(dist_charts)})</h2>{dist_chart_note}
  <div class="legend">
    <span><span class="swatch" style="background:{_COL_BASE};"></span>Baseline</span>
    <span><span class="swatch" style="background:{_COL_CURR};"></span>Current</span>
  </div>
  <div class="chart-grid">{"".join(dist_charts)}</div>
</div>

<div class="card">
  <h2>Missingness Shift Signal</h2>
  {_svg_missingness(report.ranked_features, float(report.config_summary.get("missingness_threshold", 0.05)))}
</div>

{perf_html}
{issues_html}

<div class="card">
  <h2>Limitations &amp; Methodology</h2>
  <ul class="alert-list">{lim_items}</ul>
  <h3>Dataset Manifest</h3>
  <p class="mono muted">
    seed={report.manifest.seed} |
    baseline={_esc(report.manifest.baseline_name)} ({report.manifest.baseline_sha256[:16]}…) |
    current={_esc(report.manifest.current_name)} ({report.manifest.current_sha256[:16]}…) |
    config={report.manifest.config_sha256[:16]}… |
    python={_esc(report.manifest.python_version)} |
    source_rows_exported=false
  </p>
</div>
"""


def render_html(report: ComparisonReport) -> str:
    """Render a self-contained offline HTML report with inline SVG charts."""
    body = _render_window_body(report)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DriftQuarry — {_esc(report.window_name)}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>DriftQuarry — {_esc(report.window_name)}</h1>
      <div class="subtitle">Evidence-driven local-first drift observatory · v{_esc(report.tool_version)} · offline self-contained report</div>
    </div>
    <div>{_status_badge(report.overall_status)}</div>
  </header>
  {body}
  <footer>Generated locally by DriftQuarry v{_esc(report.tool_version)} · No external network assets · No source rows exported</footer>
</div>
</body>
</html>
"""


def render_multi_window_html(report: MultiWindowReport) -> str:
    """Render an offline multi-window HTML observatory report with trend charts."""
    rows = []
    for o in report.window_outcomes:
        f1_s = (
            f"{_fmt(o.baseline_macro_f1)} → {_fmt(o.current_macro_f1)}"
            if o.current_macro_f1 is not None
            else "unavailable"
        )
        rows.append(
            f"<tr>"
            f'<td><a href="#win-{_esc(o.window_name)}" class="mono">{_esc(o.window_name)}</a></td>'
            f'<td class="muted">{_esc(o.latent_scenario or "n/a")}</td>'
            f"<td>{_status_badge(o.overall_status)}</td>"
            f"<td>{_status_badge('alert' if o.data_drift_alert else 'ok')}</td>"
            f"<td>{_status_badge('alert' if o.missingness_alert else 'ok')}</td>"
            f"<td>{_status_badge('alert' if o.performance_alert else ('unavailable' if o.n_labeled_current == 0 else 'ok'))}</td>"
            f'<td class="num mono">{_fmt(o.max_numeric_ks)}</td>'
            f'<td class="num mono">{_fmt(o.max_categorical_js)}</td>'
            f'<td class="num mono">{_fmt_pct(o.max_missingness_delta)}</td>'
            f'<td class="num mono">{f1_s}</td>'
            f'<td class="num mono">{_fmt(o.current_brier)}</td>'
            f'<td class="num mono">{_fmt(o.current_roc_auc)}</td>'
            f"</tr>"
        )

    bench_html = ""
    if report.experiment_evaluation:
        ev: dict[str, Any] = report.experiment_evaluation
        bench_html = f"""
<div class="kpi-grid">
  <div class="kpi">
    <div class="kpi-label">Stable False Positives (Drift)</div>
    <div class="kpi-value">{ev.get("stable_drift_false_positives", 0)} / {ev.get("n_stable_windows", 0)}</div>
    <div class="kpi-sub">Pre-registered default thresholds</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Stable False Positives (Perf)</div>
    <div class="kpi-value">{ev.get("stable_perf_false_positives", 0)} / {ev.get("n_stable_windows", 0)}</div>
    <div class="kpi-sub">Bootstrap CI excludes 0</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Injected Drift Detected</div>
    <div class="kpi-value">{ev.get("injected_drift_detected", 0)} / {ev.get("n_injected_drift_windows", 0)}</div>
    <div class="kpi-sub">Covariate &amp; categorical/missingness</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Injected Perf Drop Detected</div>
    <div class="kpi-value">{ev.get("injected_perf_detected", 0)} / {ev.get("n_injected_perf_windows", 0)}</div>
    <div class="kpi-sub">Concept drift window(s)</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Unlabeled Windows Safe</div>
    <div class="kpi-value">{ev.get("label_unavailable_handled", 0)} / {ev.get("n_label_unavailable_windows", 0)}</div>
    <div class="kpi-sub">Perf explicitly unavailable</div>
  </div>
</div>
"""

    detail_sections = []
    for win in report.windows:
        detail_sections.append(
            f'<section id="win-{_esc(win.window_name)}" class="card">'
            f'<h2>Window: <span class="mono">{_esc(win.window_name)}</span> {_status_badge(win.overall_status)}</h2>'
            f'<p class="muted">{_esc(win.narrative_summary)}</p>'
            f'<div class="chart-grid">'
            f'<div class="chart-box">{_svg_ranked_effects(win.ranked_features, float(win.config_summary.get("ks_threshold", 0.15)), float(win.config_summary.get("js_threshold", 0.15)), max_n=8)}</div>'
            + (
                f'<div class="chart-box">{_svg_numeric_histogram(win.ranked_features[0]) if win.ranked_features[0].feature_type == "numeric" else _svg_categorical_bars(win.ranked_features[0])}</div>'
                if win.ranked_features
                else ""
            )
            + "</div>"
            + (
                '<p class="muted" style="margin-top:8px;">Top alerts: '
                + _esc(" | ".join(win.alert_reasons[:3]))
                + "</p>"
                if win.alert_reasons
                else ""
            )
            + "</section>"
        )

    lim_items = "".join(f"<li>{_esc(lim)}</li>" for lim in report.limitations)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(report.title)}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>{_esc(report.title)}</h1>
      <div class="subtitle">Deterministic synthetic observatory · seed={report.seed} · v{_esc(report.tool_version)} · offline self-contained HTML</div>
    </div>
    <div><span class="badge badge-muted">{len(report.window_outcomes)} windows</span></div>
  </header>

  {bench_html}

  <div class="card">
    <h2>Performance Trend Across Windows</h2>
    {_svg_performance_trend(report.window_outcomes)}
  </div>

  <div class="card">
    <h2>Window Comparison Summary</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Window</th><th>Latent Scenario</th><th>Overall</th>
            <th>Data Drift</th><th>Missingness</th><th>Performance</th>
            <th class="num">Max KS</th><th class="num">Max JS</th>
            <th class="num">Max Miss Δ</th><th class="num">Macro-F1 (B→C)</th>
            <th class="num">Brier</th><th class="num">ROC AUC</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
  </div>

  {"".join(detail_sections)}

  <div class="card">
    <h2>Limitations &amp; Baseline Manifest</h2>
    <ul class="alert-list">{lim_items}</ul>
    <p class="mono muted">
      baseline={_esc(report.baseline_info.get("name", "baseline"))} |
      rows={report.baseline_info.get("rows", 0)} |
      features={report.baseline_info.get("feature_count", 0)} |
      sha256={_esc(str(report.baseline_info.get("sha256", ""))[:16])}… |
      config={_esc(str(report.baseline_info.get("config_sha256", ""))[:16])}… |
      source_rows_exported=false
    </p>
  </div>

  <footer>Generated locally by DriftQuarry v{_esc(report.tool_version)} · No external network assets · Synthetic demo data only</footer>
</div>
</body>
</html>
"""
