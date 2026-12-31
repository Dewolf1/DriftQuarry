"""Classification performance monitoring with explicit undefined states & bootstrap CIs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from driftquarry.config import ColumnConfig, PerformanceConfig
from driftquarry.models import (
    MetricDeltaResult,
    MetricResult,
    PerformanceComparison,
    PerformanceSummary,
)


def _canonicalize_label(val: object) -> str:
    """Normalize labels so 1, 1.0, and '1' map consistently to '1'."""
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if math.isfinite(float(val)) and float(val).is_integer():
            return str(int(round(float(val))))
        return str(float(val))
    s = str(val).strip()
    try:
        f = float(s)
        if math.isfinite(f) and f.is_integer() and ("." in s):
            return str(int(round(f)))
    except ValueError:
        pass
    return s


def _extract_valid_probabilities(
    df: pd.DataFrame,
    cols_cfg: ColumnConfig,
    classes: list[str],
    pos_label: str | None,
) -> tuple[np.ndarray | None, int, str | None, list[str]]:
    """Extract binary or multiclass probability array aligned to df.index.

    Returns (probs_array, n_valid, mode, warnings) where mode is 'binary' | 'multiclass' | None.
    """
    warnings: list[str] = []
    if cols_cfg.probability_columns:
        canon_map = {_canonicalize_label(k): v for k, v in cols_cfg.probability_columns.items()}
        if not all(c in canon_map and canon_map[c] in df.columns for c in classes):
            return None, 0, None, ["Multiclass probability_columns incomplete for observed classes."]
        mat = np.column_stack(
            [pd.to_numeric(df[canon_map[c]], errors="coerce").to_numpy(dtype=float) for c in classes]
        )
        finite_row = np.all(np.isfinite(mat), axis=1)
        in_bounds = np.all((mat >= -1e-9) & (mat <= 1.0 + 1e-9), axis=1)
        row_sums = np.sum(mat, axis=1)
        sums_ok = np.abs(row_sums - 1.0) <= 0.05
        valid = finite_row & in_bounds & sums_ok
        n_valid = int(valid.sum())
        if n_valid < len(df):
            warnings.append(
                f"{len(df) - n_valid} row(s) had invalid/missing/unnormalized multiclass probabilities."
            )
        if n_valid == 0:
            return None, 0, None, warnings
        out = np.full_like(mat, np.nan, dtype=float)
        clipped = np.clip(mat[valid], 0.0, 1.0)
        # Inputs accepted within the sum tolerance must be normalized before scoring.
        out[valid] = clipped / clipped.sum(axis=1, keepdims=True)
        return out, n_valid, "multiclass", warnings

    if cols_cfg.probability and cols_cfg.probability in df.columns and len(classes) <= 2:
        p = pd.to_numeric(df[cols_cfg.probability], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(p) & (p >= -1e-9) & (p <= 1.0 + 1e-9)
        n_valid = int(valid.sum())
        if n_valid < len(df):
            warnings.append(
                f"{len(df) - n_valid} row(s) had invalid/missing/out-of-range probabilities."
            )
        if n_valid == 0 or pos_label is None:
            return None, n_valid, None, warnings
        out = np.full(len(df), np.nan, dtype=float)
        out[valid] = np.clip(p[valid], 0.0, 1.0)
        return out, n_valid, "binary", warnings

    return None, 0, None, warnings


def _percentile_ci(samples: list[float], ci_level: float) -> tuple[float | None, float | None]:
    if len(samples) < 10:
        return None, None
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10:
        return None, None
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(arr, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def _fast_binary_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact ROC AUC via Mann-Whitney U / average ranks (matches sklearn)."""
    n_pos = int(np.sum(y_bin))
    n_neg = int(y_bin.size - n_pos)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    # Compute average ranks (1-indexed) for ties
    n = y_bin.size
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_mask = y_bin[order] == 1
    rank_sum_pos = float(np.sum(ranks[pos_mask]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_cm_metrics(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    n_classes: int,
) -> tuple[np.ndarray, float, float, float, float]:
    """Fast confusion matrix + accuracy + macro P/R/F1 in pure NumPy."""
    cm = np.bincount(
        y_true_idx * n_classes + y_pred_idx, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)
    total = int(y_true_idx.size)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    acc = float(tp.sum() / total) if total > 0 else 0.0
    prec_denom = tp + fp
    rec_denom = tp + fn
    prec = np.divide(tp, prec_denom, out=np.zeros_like(tp), where=prec_denom > 0)
    rec = np.divide(tp, rec_denom, out=np.zeros_like(tp), where=rec_denom > 0)
    f1_denom = prec + rec
    f1 = np.divide(2.0 * prec * rec, f1_denom, out=np.zeros_like(tp), where=f1_denom > 0)
    return cm, acc, float(np.mean(prec)), float(np.mean(rec)), float(np.mean(f1))


def _compute_single_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    pos_label: str | None,
    probs: np.ndarray | None,
    prob_mode: str | None,
) -> dict[str, tuple[float | None, str, str]]:
    """Compute point estimates with explicit status/reason for undefined metrics."""
    out: dict[str, tuple[float | None, str, str]] = {}
    n_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    yt_idx = np.fromiter((class_to_idx[v] for v in y_true), dtype=int, count=y_true.size)
    yp_idx = np.fromiter((class_to_idx[v] for v in y_pred), dtype=int, count=y_pred.size)

    cm, acc, mac_p, mac_r, mac_f1 = _fast_cm_metrics(yt_idx, yp_idx, n_classes)
    out["accuracy"] = (acc, "ok", "")
    out["macro_f1"] = (mac_f1, "ok", "")
    out["macro_precision"] = (mac_p, "ok", "")
    out["macro_recall"] = (mac_r, "ok", "")

    if n_classes == 2 and pos_label in class_to_idx:
        p_idx = class_to_idx[pos_label]
        tp = float(cm[p_idx, p_idx])
        pred_pos = float(cm[:, p_idx].sum())
        true_pos = float(cm[p_idx, :].sum())
        if pred_pos > 0:
            out["precision"] = (tp / pred_pos, "ok", "")
        else:
            out["precision"] = (
                None,
                "undefined",
                f"No positive predictions ('{pos_label}') observed in window.",
            )
        if true_pos > 0:
            out["recall"] = (tp / true_pos, "ok", "")
        else:
            out["recall"] = (
                None,
                "undefined",
                f"No positive true labels ('{pos_label}') observed in window.",
            )
    else:
        reason = "Binary precision/recall only reported for 2-class problems with resolved positive_label."
        out["precision"] = (None, "undefined", reason)
        out["recall"] = (None, "undefined", reason)

    # ROC AUC — strictly only when legal/defined
    if probs is None or prob_mode is None:
        out["roc_auc"] = (
            None,
            "undefined",
            "Probability column(s) unavailable or invalid for ROC AUC.",
        )
        out["brier_score"] = (
            None,
            "undefined",
            "Probability column(s) unavailable or invalid for Brier score.",
        )
    elif prob_mode == "binary":
        assert pos_label is not None
        valid_mask = np.isfinite(probs)
        yt = y_true[valid_mask]
        pv = probs[valid_mask]
        if yt.size == 0:
            out["roc_auc"] = (None, "undefined", "No rows with valid probabilities.")
            out["brier_score"] = (None, "undefined", "No rows with valid probabilities.")
        else:
            yb = (yt == pos_label).astype(int)
            out["brier_score"] = (float(np.mean((pv - yb) ** 2)), "ok", "")
            n_pos = int(np.sum(yb))
            if n_pos == 0 or n_pos == yb.size:
                out["roc_auc"] = (
                    None,
                    "undefined",
                    "Only one true class present; ROC AUC is mathematically undefined.",
                )
            else:
                out["roc_auc"] = (_fast_binary_auc(yb, pv), "ok", "")
    else:
        # Multiclass
        valid_mask = np.all(np.isfinite(probs), axis=1)
        yt = y_true[valid_mask]
        pv = probs[valid_mask]
        if yt.size == 0:
            out["roc_auc"] = (None, "undefined", "No rows with valid multiclass probabilities.")
            out["brier_score"] = (None, "undefined", "No rows with valid multiclass probabilities.")
        else:
            y_idx = np.fromiter((class_to_idx[v] for v in yt), dtype=int, count=yt.size)
            onehot = np.zeros_like(pv, dtype=float)
            onehot[np.arange(yt.size), y_idx] = 1.0
            out["brier_score"] = (float(np.mean(np.sum((pv - onehot) ** 2, axis=1))), "ok", "")
            if n_classes < 2 or np.unique(y_idx).size < n_classes:
                out["roc_auc"] = (
                    None,
                    "undefined",
                    "Not all classes appear in true labels; multiclass ROC AUC undefined.",
                )
            elif n_classes == 2:
                out["roc_auc"] = (_fast_binary_auc((y_idx == 1).astype(int), pv[:, 1]), "ok", "")
            else:
                out["roc_auc"] = (
                    float(
                        roc_auc_score(
                            y_idx,
                            pv,
                            multi_class="ovr",
                            average="macro",
                            labels=list(range(n_classes)),
                        )
                    ),
                    "ok",
                    "",
                )
    return out


def _resolve_positive_label(classes: list[str], configured: str | int | float | None) -> str | None:
    if len(classes) == 2:
        if configured is not None:
            canon = _canonicalize_label(configured)
            if canon in classes:
                return canon
        # Deterministic fallback: sorted second class (e.g., "1" in ["0", "1"])
        return classes[1]
    if len(classes) == 1 and configured is not None:
        return _canonicalize_label(configured)
    return None


def evaluate_window_performance(
    df: pd.DataFrame,
    cols_cfg: ColumnConfig,
    perf_cfg: PerformanceConfig,
    *,
    classes_override: list[str] | None = None,
    seed: int = 20260101,
) -> tuple[PerformanceSummary, dict[str, list[float]]]:
    """Evaluate classification performance for one window plus bootstrap replicate arrays."""
    n_total = int(len(df))
    label_col = cols_cfg.label
    pred_col = cols_cfg.prediction

    if not label_col or label_col not in df.columns:
        return (
            PerformanceSummary(
                available=False,
                status="unavailable",
                reason=f"Label column '{label_col}' is not present in this window.",
                n_total=n_total,
                n_labeled=0,
                n_valid_predictions=0,
                n_valid_probabilities=0,
            ),
            {},
        )
    if not pred_col or pred_col not in df.columns:
        return (
            PerformanceSummary(
                available=False,
                status="unavailable",
                reason=f"Prediction column '{pred_col}' is not present in this window.",
                n_total=n_total,
                n_labeled=int(df[label_col].notna().sum()),
                n_valid_predictions=0,
                n_valid_probabilities=0,
            ),
            {},
        )

    label_present = df[label_col].notna()
    pred_present = df[pred_col].notna()
    n_labeled = int(label_present.sum())
    if n_labeled == 0:
        return (
            PerformanceSummary(
                available=False,
                status="unavailable",
                reason="Label column is present but contains 0 non-missing true labels.",
                n_total=n_total,
                n_labeled=0,
                n_valid_predictions=0,
                n_valid_probabilities=0,
            ),
            {},
        )

    valid_mask = label_present & pred_present
    sub = df.loc[valid_mask]
    n_valid = int(len(sub))
    if n_valid == 0:
        return (
            PerformanceSummary(
                available=False,
                status="unavailable",
                reason="No rows have both non-missing true label and prediction.",
                n_total=n_total,
                n_labeled=n_labeled,
                n_valid_predictions=0,
                n_valid_probabilities=0,
            ),
            {},
        )

    y_true = np.array([_canonicalize_label(v) for v in sub[label_col].tolist()], dtype=object)
    y_pred = np.array([_canonicalize_label(v) for v in sub[pred_col].tolist()], dtype=object)
    observed_classes = set(y_true.tolist()) | set(y_pred.tolist())
    # A window may omit a true class; explicit probability columns still define its class space.
    configured_classes = {_canonicalize_label(k) for k in cols_cfg.probability_columns}
    classes = sorted(observed_classes | configured_classes | set(classes_override or []))
    pos_label = _resolve_positive_label(classes, cols_cfg.positive_label)

    probs, n_valid_prob, prob_mode, prob_warnings = _extract_valid_probabilities(
        sub, cols_cfg, classes, pos_label
    )
    warnings = list(prob_warnings)
    if n_valid < n_labeled:
        warnings.append(f"{n_labeled - n_valid} labeled row(s) excluded due to missing predictions.")

    if len(classes) == 1:
        cm = [[n_valid]]
    else:
        c2i = {c: i for i, c in enumerate(classes)}
        yt_i = np.fromiter((c2i[v] for v in y_true), dtype=int, count=n_valid)
        yp_i = np.fromiter((c2i[v] for v in y_pred), dtype=int, count=n_valid)
        cm = np.bincount(yt_i * len(classes) + yp_i, minlength=len(classes) ** 2).reshape(
            len(classes), len(classes)
        ).tolist()
    point = _compute_single_metrics(y_true, y_pred, classes, pos_label, probs, prob_mode)

    sufficient = n_valid >= perf_cfg.min_labeled_samples
    boot_replicates: dict[str, list[float]] = {k: [] for k in point}

    if sufficient and perf_cfg.n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        skipped_auc = 0
        for _ in range(perf_cfg.n_bootstrap):
            idx = rng.integers(0, n_valid, size=n_valid)
            yt_b = y_true[idx]
            yp_b = y_pred[idx]
            pr_b = probs[idx] if probs is not None else None
            m_b = _compute_single_metrics(yt_b, yp_b, classes, pos_label, pr_b, prob_mode)
            for name, (val, status, _) in m_b.items():
                if status == "ok" and val is not None:
                    boot_replicates[name].append(val)
                elif name == "roc_auc" and point["roc_auc"][1] == "ok":
                    skipped_auc += 1
        if skipped_auc > 0:
            warnings.append(
                f"Skipped {skipped_auc}/{perf_cfg.n_bootstrap} bootstrap resample(s) for ROC AUC "
                "due to single-class draws."
            )
    elif not sufficient:
        warnings.append(
            f"Labeled sample count ({n_valid}) < min_labeled_samples "
            f"({perf_cfg.min_labeled_samples}); bootstrap CIs and alerts disabled."
        )

    metrics: dict[str, MetricResult] = {}
    for name, (val, status, reason) in point.items():
        if not sufficient and status == "ok":
            metrics[name] = MetricResult(
                name=name,
                value=val,
                status="insufficient_sample",
                reason=(
                    f"Computed point estimate on n={n_valid} (< {perf_cfg.min_labeled_samples}); "
                    "insufficient sample for alerting or CIs."
                ),
            )
        else:
            ci_lo, ci_hi = (
                _percentile_ci(boot_replicates[name], perf_cfg.ci_level)
                if sufficient and status == "ok"
                else (None, None)
            )
            metrics[name] = MetricResult(
                name=name,
                value=val,
                status=status,
                reason=reason,
                ci_low=ci_lo,
                ci_high=ci_hi,
            )

    summary = PerformanceSummary(
        available=True,
        status="ok" if sufficient else "insufficient_sample",
        reason="" if sufficient else f"n={n_valid} < min_labeled_samples={perf_cfg.min_labeled_samples}.",
        n_total=n_total,
        n_labeled=n_labeled,
        n_valid_predictions=n_valid,
        n_valid_probabilities=n_valid_prob,
        classes=classes,
        positive_label=pos_label,
        confusion_matrix=cm,
        metrics=metrics,
        n_bootstrap=perf_cfg.n_bootstrap if sufficient else 0,
        ci_level=perf_cfg.ci_level,
        warnings=warnings,
    )
    return summary, boot_replicates


def _build_interpretation(
    *,
    perf_available: bool,
    perf_status: str,
    perf_alert: bool,
    data_drift_alert: bool,
    missingness_alert: bool,
) -> str:
    any_data_shift = data_drift_alert or missingness_alert
    if not perf_available:
        if any_data_shift:
            return (
                "Input data/missingness drift detected, but ground-truth labels are unavailable "
                "in the current window. Model performance impact cannot be determined yet."
            )
        return (
            "No material input data drift detected. Ground-truth labels are unavailable, "
            "so silent performance degradation (e.g., label-mapping change) cannot be ruled out."
        )
    if perf_status != "ok":
        return (
            "Labeled sample count is insufficient for reliable performance alerting; "
            "treat point estimates as exploratory only."
        )
    if perf_alert and any_data_shift:
        return (
            "Both input drift and observed performance degradation occurred. "
            "Marginal drift tests alone do not prove whether degradation is caused solely by "
            "covariate shift, missingness, or an underlying label-mapping change."
        )
    if perf_alert and not any_data_shift:
        return (
            "Observed performance degradation occurred with limited marginal input shift. "
            "Consistent with possible label-mapping/concept change, label noise, unmeasured "
            "features, or multivariate interaction shift — not proven from marginal tests alone."
        )
    if not perf_alert and any_data_shift:
        return (
            "Input data/missingness drift detected without material observed performance "
            "degradation. Shift may involve less influential features, a region where the model "
            "generalizes well, or a preserved underlying label mapping."
        )
    return (
        "No material input drift or observed performance degradation detected under the "
        "configured pre-registered thresholds."
    )


def compare_performance(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    cols_cfg: ColumnConfig,
    perf_cfg: PerformanceConfig,
    *,
    seed: int,
    data_drift_alert: bool,
    missingness_alert: bool,
) -> PerformanceComparison:
    """Compare baseline vs current classification performance with bootstrap delta CIs."""
    # Determine unified class space if both have labels
    union_classes: list[str] | None = None
    if cols_cfg.label and cols_cfg.label in baseline_df.columns and cols_cfg.label in current_df.columns:
        b_lbls = baseline_df[cols_cfg.label].dropna().map(_canonicalize_label)
        c_lbls = current_df[cols_cfg.label].dropna().map(_canonicalize_label)
        if not b_lbls.empty and not c_lbls.empty:
            union_set = set(b_lbls.tolist()) | set(c_lbls.tolist())
            if cols_cfg.prediction and cols_cfg.prediction in baseline_df.columns:
                union_set |= set(baseline_df[cols_cfg.prediction].dropna().map(_canonicalize_label).tolist())
            if cols_cfg.prediction and cols_cfg.prediction in current_df.columns:
                union_set |= set(current_df[cols_cfg.prediction].dropna().map(_canonicalize_label).tolist())
            union_classes = sorted(union_set)

    base_sum, base_boot = evaluate_window_performance(
        baseline_df, cols_cfg, perf_cfg, classes_override=union_classes, seed=seed
    )
    curr_sum, curr_boot = evaluate_window_performance(
        current_df, cols_cfg, perf_cfg, classes_override=union_classes, seed=seed + 1
    )

    if not base_sum.available or not curr_sum.available:
        reason = (
            base_sum.reason if not base_sum.available else curr_sum.reason
        )
        interp = _build_interpretation(
            perf_available=False,
            perf_status="unavailable",
            perf_alert=False,
            data_drift_alert=data_drift_alert,
            missingness_alert=missingness_alert,
        )
        return PerformanceComparison(
            available=False,
            status="unavailable",
            reason=reason,
            baseline=base_sum,
            current=curr_sum,
            deltas={},
            alert=False,
            alert_reasons=[],
            interpretation=interp,
        )

    both_sufficient = base_sum.status == "ok" and curr_sum.status == "ok"
    alert_specs: dict[str, tuple[str, float | None]] = {
        "macro_f1": ("higher_is_better", perf_cfg.macro_f1_drop_threshold),
        "accuracy": ("higher_is_better", perf_cfg.accuracy_drop_threshold),
        "roc_auc": ("higher_is_better", perf_cfg.roc_auc_drop_threshold),
        "brier_score": ("lower_is_better", perf_cfg.brier_increase_threshold),
        "precision": ("higher_is_better", None),
        "recall": ("higher_is_better", None),
        "macro_precision": ("higher_is_better", None),
        "macro_recall": ("higher_is_better", None),
    }

    deltas: dict[str, MetricDeltaResult] = {}
    alert_reasons: list[str] = []

    for name, (direction, threshold) in alert_specs.items():
        bm = base_sum.metrics.get(name)
        cm = curr_sum.metrics.get(name)
        if bm is None or cm is None or bm.value is None or cm.value is None:
            reason = (
                (bm.reason if bm and bm.value is None else "")
                or (cm.reason if cm and cm.value is None else "Undefined in one or both windows.")
            )
            deltas[name] = MetricDeltaResult(
                name=name,
                baseline=bm.value if bm else None,
                current=cm.value if cm else None,
                delta=None,
                ci_low=None,
                ci_high=None,
                threshold=threshold,
                direction=direction,
                status="undefined",
                alert=False,
                reason=reason,
            )
            continue

        delta_val = float(cm.value - bm.value)
        bb = base_boot.get(name, [])
        cb = curr_boot.get(name, [])
        k = min(len(bb), len(cb))
        diff_samples = [cb[i] - bb[i] for i in range(k)] if (both_sufficient and k >= 10) else []
        ci_lo, ci_hi = _percentile_ci(diff_samples, perf_cfg.ci_level)

        m_alert = False
        if not both_sufficient:
            m_status = "insufficient_sample"
            m_reason = "Insufficient labeled samples for alerting or bootstrap delta CI."
        elif threshold is None:
            m_status = "ok"
            m_reason = "Informational metric (no alert threshold configured)."
        else:
            if direction == "higher_is_better":
                degraded = (bm.value - cm.value) >= threshold
                ci_clear = (ci_hi is not None and ci_hi < 0.0) if perf_cfg.require_ci_excludes_zero else True
                if degraded and (ci_clear or ci_hi is None):
                    m_alert = True
                    m_reason = (
                        f"{name} dropped by {bm.value - cm.value:.3f} "
                        f"(>= {threshold:.2f}; delta={delta_val:+.3f}"
                        + (f", CI [{ci_lo:+.3f}, {ci_hi:+.3f}]" if ci_lo is not None and ci_hi is not None else "")
                        + ")."
                    )
                    alert_reasons.append(m_reason)
                elif degraded and not ci_clear:
                    m_reason = (
                        f"{name} dropped by {bm.value - cm.value:.3f} (>= {threshold:.2f}), "
                        f"but bootstrap CI [{ci_lo:+.3f}, {ci_hi:+.3f}] spans 0 (uncertain)."
                    )
                else:
                    m_reason = f"Within threshold (delta={delta_val:+.3f})."
            else:
                degraded = (cm.value - bm.value) >= threshold
                ci_clear = (ci_lo is not None and ci_lo > 0.0) if perf_cfg.require_ci_excludes_zero else True
                if degraded and (ci_clear or ci_lo is None):
                    m_alert = True
                    m_reason = (
                        f"{name} worsened (increased) by {cm.value - bm.value:.3f} "
                        f"(>= {threshold:.2f}; delta={delta_val:+.3f}"
                        + (f", CI [{ci_lo:+.3f}, {ci_hi:+.3f}]" if ci_lo is not None and ci_hi is not None else "")
                        + ")."
                    )
                    alert_reasons.append(m_reason)
                elif degraded and not ci_clear:
                    m_reason = (
                        f"{name} increased by {cm.value - bm.value:.3f} (>= {threshold:.2f}), "
                        f"but bootstrap CI [{ci_lo:+.3f}, {ci_hi:+.3f}] spans 0 (uncertain)."
                    )
                else:
                    m_reason = f"Within threshold (delta={delta_val:+.3f})."
            m_status = "ok"

        deltas[name] = MetricDeltaResult(
            name=name,
            baseline=bm.value,
            current=cm.value,
            delta=delta_val,
            ci_low=ci_lo,
            ci_high=ci_hi,
            threshold=threshold,
            direction=direction,
            status=m_status,
            alert=m_alert,
            reason=m_reason,
        )

    perf_alert = len(alert_reasons) > 0
    overall_status = "ok" if both_sufficient else "insufficient_sample"
    interp = _build_interpretation(
        perf_available=True,
        perf_status=overall_status,
        perf_alert=perf_alert,
        data_drift_alert=data_drift_alert,
        missingness_alert=missingness_alert,
    )

    return PerformanceComparison(
        available=True,
        status=overall_status,
        reason="" if both_sufficient else "Insufficient labeled sample count in baseline or current.",
        baseline=base_sum,
        current=curr_sum,
        deltas=deltas,
        alert=perf_alert,
        alert_reasons=alert_reasons,
        interpretation=interp,
    )
