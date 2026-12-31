"""Performance monitoring, undefined metric states, and bootstrap CI tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from driftquarry.config import ColumnConfig, Config, PerformanceConfig
from driftquarry.performance import compare_performance, evaluate_window_performance
from driftquarry.pipeline import compare_dataframes
from tests.conftest import make_synthetic_frame


def test_missing_true_labels_marks_performance_unavailable() -> None:
    base = make_synthetic_frame(seed=1, n=300, include_labels=True)
    curr = make_synthetic_frame(seed=2, n=300, include_labels=False)
    rep = compare_dataframes(base, curr, Config(seed=42))
    assert rep.performance.available is False
    assert rep.performance.status == "unavailable"
    assert rep.performance_alert is False
    assert "unavailable" in rep.performance.interpretation.lower()

    # Also when target column is dropped completely
    curr_dropped = curr.drop(columns=["target"])
    rep2 = compare_dataframes(base, curr_dropped, Config(seed=42))
    assert rep2.performance.available is False


def test_undefined_metrics_single_class_and_missing_probs() -> None:
    # Single true class makes ROC AUC mathematically undefined; zero pos preds makes precision undefined
    df = pd.DataFrame(
        {
            "target": [0] * 40,
            "prediction": [0] * 40,
            "probability": np.linspace(0.05, 0.45, 40),
        }
    )
    summary, _ = evaluate_window_performance(df, ColumnConfig(), PerformanceConfig(n_bootstrap=50))
    assert summary.available is True
    assert summary.metrics["roc_auc"].status == "undefined"
    assert summary.metrics["roc_auc"].value is None
    assert summary.metrics["precision"].status == "undefined"
    assert summary.metrics["recall"].status == "undefined"
    assert summary.metrics["brier_score"].status == "ok"
    assert summary.metrics["accuracy"].value == 1.0

    # Missing probability column leaves ROC AUC and Brier undefined
    df2 = pd.DataFrame({"target": [0, 1] * 25, "prediction": [0, 1] * 25})
    summary2, _ = evaluate_window_performance(df2, ColumnConfig(), PerformanceConfig(n_bootstrap=50))
    assert summary2.metrics["roc_auc"].status == "undefined"
    assert summary2.metrics["brier_score"].status == "undefined"
    assert summary2.metrics["macro_f1"].value == 1.0


def test_concept_drift_triggers_perf_alert_without_claiming_proven() -> None:
    base = make_synthetic_frame(seed=10, n=400, flip_labels=False)
    curr = make_synthetic_frame(seed=11, n=400, flip_labels=True)
    rep = compare_dataframes(base, curr, Config(seed=42))
    assert rep.data_drift_alert is False
    assert rep.performance_alert is True
    assert rep.overall_status == "alert"
    d_f1 = rep.performance.deltas["macro_f1"]
    assert d_f1.alert is True
    assert d_f1.ci_high is not None and d_f1.ci_high < 0.0
    assert "not proven" in rep.performance.interpretation.lower()


def test_bootstrap_determinism_and_low_sample_guard() -> None:
    base = make_synthetic_frame(seed=20, n=200)
    curr = make_synthetic_frame(seed=21, n=200)
    pc = PerformanceConfig(n_bootstrap=80, min_labeled_samples=30)
    r1 = compare_performance(
        base, curr, ColumnConfig(), pc, seed=123, data_drift_alert=False, missingness_alert=False
    )
    r2 = compare_performance(
        base, curr, ColumnConfig(), pc, seed=123, data_drift_alert=False, missingness_alert=False
    )
    assert r1.deltas["macro_f1"].ci_low == r2.deltas["macro_f1"].ci_low
    assert r1.deltas["macro_f1"].ci_high == r2.deltas["macro_f1"].ci_high

    small = base.iloc[:10].copy()
    r_small = compare_performance(
        base, small, ColumnConfig(), pc, seed=123, data_drift_alert=False, missingness_alert=False
    )
    assert r_small.status == "insufficient_sample"
    assert r_small.alert is False
    assert r_small.current.n_bootstrap == 0


def test_multiclass_metrics_and_probabilities() -> None:
    rng = np.random.default_rng(5)
    n = 120
    y = rng.choice(["low", "mid", "high"], size=n)
    probs = rng.dirichlet([2.0, 2.0, 2.0], size=n)
    # Nudge true class higher so metrics are meaningful
    cls_list = ["high", "low", "mid"]
    for i, lbl in enumerate(y):
        probs[i, cls_list.index(lbl)] += 1.5
    probs /= probs.sum(axis=1, keepdims=True)
    preds = [cls_list[i] for i in np.argmax(probs, axis=1)]

    df = pd.DataFrame(
        {
            "target": y,
            "prediction": preds,
            "p_high": probs[:, 0],
            "p_low": probs[:, 1],
            "p_mid": probs[:, 2],
        }
    )
    cols = ColumnConfig(
        probability=None,
        probability_columns={"high": "p_high", "low": "p_low", "mid": "p_mid"},
        positive_label=None,
    )
    summary, _ = evaluate_window_performance(df, cols, PerformanceConfig(n_bootstrap=40))
    assert summary.available is True
    assert summary.metrics["roc_auc"].status == "ok"
    assert summary.metrics["brier_score"].status == "ok"
    assert summary.metrics["macro_f1"].value is not None and summary.metrics["macro_f1"].value > 0.6
    assert len(summary.confusion_matrix) == 3


def test_single_class_with_probability_columns_leaves_roc_auc_undefined() -> None:
    df = pd.DataFrame(
        {
            "target": ["a"] * 30,
            "prediction": ["a"] * 30,
            "p_a": [0.98] * 30,
            "p_b": [0.02] * 30,
        }
    )
    cols = ColumnConfig(
        probability=None,
        probability_columns={"a": "p_a", "b": "p_b"},
        positive_label=None,
    )
    summary, _ = evaluate_window_performance(df, cols, PerformanceConfig(n_bootstrap=0))
    assert summary.available is True
    assert summary.metrics["roc_auc"].status == "undefined"
    assert summary.metrics["roc_auc"].value is None
    assert summary.metrics["brier_score"].status == "ok"


def test_multiclass_probabilities_within_sum_tolerance_compute_roc_auc() -> None:
    # Each row sums to 0.98 (within the 0.05 tolerance allowed by _extract_valid_probabilities).
    rows = [
        ("a", "a", 0.78, 0.12, 0.08),
        ("b", "b", 0.10, 0.80, 0.08),
        ("c", "c", 0.10, 0.08, 0.80),
    ] * 10
    df = pd.DataFrame(rows, columns=["target", "prediction", "p_a", "p_b", "p_c"])
    cols = ColumnConfig(
        probability=None,
        probability_columns={"a": "p_a", "b": "p_b", "c": "p_c"},
        positive_label=None,
    )
    summary, _ = evaluate_window_performance(df, cols, PerformanceConfig(n_bootstrap=0))
    assert summary.available is True
    assert summary.metrics["roc_auc"].status == "ok"
    assert summary.metrics["roc_auc"].value == 1.0
    assert summary.metrics["brier_score"].status == "ok"


def test_two_class_probability_columns_use_binary_auc() -> None:
    df = pd.DataFrame({
        "target": ["a", "b"] * 20,
        "prediction": ["a", "b"] * 20,
        "p_a": [0.8, 0.1] * 20,
        "p_b": [0.2, 0.9] * 20,
    })
    cols = ColumnConfig(probability=None, probability_columns={"a": "p_a", "b": "p_b"})
    summary, _ = evaluate_window_performance(df, cols, PerformanceConfig(n_bootstrap=0))
    assert summary.metrics["roc_auc"].status == "ok"
    assert summary.metrics["roc_auc"].value == 1.0
    assert np.isclose(summary.metrics["brier_score"].value, 0.05)
