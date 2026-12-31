"""Deterministic synthetic experiment generator for DriftQuarry demo & evaluation.

Domain: abstract industrial sensor telemetry / equipment routing (non-sensitive, synthetic only).
A single small logistic regression pipeline is trained ONCE on the train split and evaluated on
a separate reference baseline split, then on incoming windows with known latent scenarios:
  - w01_stable_iid / w02_stable_iid (IID baseline draws -> measures empirical false positives)
  - w03_covariate_shift (feature shifts with preserved underlying P(Y|X))
  - w04_categorical_missingness (category shift + unseen category + missingness surge)
  - w05_concept_drift (preserved P(X), altered underlying P(Y|X) relationship)
  - w06_label_unavailable (incoming shift with no true labels available)

Pre-registered default Config() thresholds are used unchanged (no tuning on test windows).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from driftquarry.config import Config
from driftquarry.pipeline import (
    build_multi_window_report,
    compare_csv_files,
    summarize_window_outcome,
)
from driftquarry.reporting import (
    render_html,
    render_json,
    render_markdown,
    render_multi_window_html,
    render_multi_window_markdown,
)

FEATURE_NUMERIC = [
    "sensor_temp",
    "vibration_rms",
    "pressure_delta",
    "cycle_time",
    "ambient_humidity",
    "firmware_mode",
]
FEATURE_CATEGORICAL = ["line_region", "shift_band"]


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    latent_scenario: str
    n_rows: int
    expected_data_drift: bool
    expected_missingness_drift: bool
    expected_performance_drop: bool
    labels_available: bool
    description: str


SCENARIOS: list[ScenarioSpec] = [
    ScenarioSpec(
        name="w01_stable_iid",
        latent_scenario="stable",
        n_rows=600,
        expected_data_drift=False,
        expected_missingness_drift=False,
        expected_performance_drop=False,
        labels_available=True,
        description="IID draw from reference distribution (false-positive check).",
    ),
    ScenarioSpec(
        name="w02_stable_iid",
        latent_scenario="stable",
        n_rows=600,
        expected_data_drift=False,
        expected_missingness_drift=False,
        expected_performance_drop=False,
        labels_available=True,
        description="Independent IID draw from reference distribution (false-positive check).",
    ),
    ScenarioSpec(
        name="w03_covariate_shift",
        latent_scenario="covariate_shift",
        n_rows=600,
        expected_data_drift=True,
        expected_missingness_drift=False,
        expected_performance_drop=False,
        labels_available=True,
        description=(
            "Shifted ambient_humidity (+1.1 SD), cycle_time (+0.9 SD), and mild pressure_delta "
            "shift while preserving the exact underlying P(Y|X) label mapping."
        ),
    ),
    ScenarioSpec(
        name="w04_categorical_missingness",
        latent_scenario="categorical_missingness_shift",
        n_rows=600,
        expected_data_drift=True,
        expected_missingness_drift=True,
        expected_performance_drop=False,
        labels_available=True,
        description=(
            "Category shift in line_region with unseen category 'central_new' (~18% mass) "
            "plus elevated missingness on pressure_delta (~22% vs ~3% baseline)."
        ),
    ),
    ScenarioSpec(
        name="w05_concept_drift",
        latent_scenario="concept_drift",
        n_rows=600,
        expected_data_drift=False,
        expected_missingness_drift=False,
        expected_performance_drop=True,
        labels_available=True,
        description=(
            "Feature distribution P(X) identical to baseline, but underlying label mapping "
            "P(Y|X) reverses sign on sensor_temp and vibration_rms."
        ),
    ),
    ScenarioSpec(
        name="w06_label_unavailable",
        latent_scenario="label_unavailable",
        n_rows=600,
        expected_data_drift=True,
        expected_missingness_drift=False,
        expected_performance_drop=False,
        labels_available=False,
        description=(
            "Covariate shift on sensor_temp (+0.85 SD) and ambient_humidity (+0.8 SD) "
            "with ground-truth target labels completely unavailable."
        ),
    ),
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    result: np.ndarray = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return result


def _sample_window(
    rng: np.random.Generator,
    n: int,
    scenario: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic features and true binary labels for a named scenario."""
    sensor_temp = rng.normal(65.0, 6.0, size=n)
    vibration_rms = rng.normal(2.5, 0.5, size=n)
    pressure_delta = rng.lognormal(mean=1.1, sigma=0.35, size=n)
    cycle_time = rng.normal(42.0, 4.0, size=n)
    ambient_humidity = rng.normal(50.0, 10.0, size=n)
    firmware_mode = rng.choice([1, 2, 3], size=n, p=[0.45, 0.35, 0.20]).astype(float)

    line_region = rng.choice(
        ["north", "south", "east", "west"], size=n, p=[0.30, 0.28, 0.24, 0.18]
    ).astype(object)
    shift_band = rng.choice(["day", "swing", "night"], size=n, p=[0.45, 0.35, 0.20]).astype(object)

    # Apply scenario perturbations
    if scenario == "covariate_shift":
        # Shift auxiliary/moderate features so P(X) changes strongly while model P(Y|X) stays valid
        ambient_humidity = rng.normal(61.0, 10.0, size=n)
        cycle_time = rng.normal(45.6, 4.0, size=n)
        pressure_delta = rng.lognormal(mean=1.35, sigma=0.35, size=n)
    elif scenario == "categorical_missingness_shift":
        line_region = rng.choice(
            ["north", "south", "east", "west", "central_new"],
            size=n,
            p=[0.12, 0.15, 0.25, 0.30, 0.18],
        ).astype(object)
    elif scenario == "label_unavailable":
        sensor_temp = rng.normal(70.1, 6.0, size=n)
        ambient_humidity = rng.normal(58.0, 10.0, size=n)

    # Natural missingness masks (generated before labels using latent complete values)
    miss_pressure_rate = 0.22 if scenario == "categorical_missingness_shift" else 0.03
    miss_humidity_rate = 0.025
    miss_shift_rate = 0.03

    # Standardized latent signals for ground-truth P(Y|X)
    z_temp = (sensor_temp - 65.0) / 6.0
    z_vib = (vibration_rms - 2.5) / 0.5
    z_press = (np.log(np.maximum(pressure_delta, 1e-3)) - 1.1) / 0.35
    z_cycle = (cycle_time - 42.0) / 4.0
    reg_effect = np.where(
        line_region == "north", 0.35, np.where(line_region == "west", -0.35, 0.0)
    )
    fw_effect = np.where(firmware_mode == 3, 0.35, np.where(firmware_mode == 1, -0.2, 0.0))

    noise = rng.normal(0.0, 0.65, size=n)
    if scenario == "concept_drift":
        # Underlying relationship flips on primary predictors even though P(X) is unchanged
        logit = -1.65 * z_temp - 1.35 * z_vib + 0.55 * z_press - 0.15 * z_cycle + reg_effect + fw_effect + noise
    else:
        logit = 1.65 * z_temp + 1.35 * z_vib + 0.55 * z_press - 0.15 * z_cycle + reg_effect + fw_effect + noise

    y = (rng.random(size=n) < _sigmoid(logit)).astype(int)

    # Inject missingness into observed DataFrame
    df = pd.DataFrame(
        {
            "sensor_temp": np.round(sensor_temp, 4),
            "vibration_rms": np.round(vibration_rms, 4),
            "pressure_delta": np.round(pressure_delta, 4),
            "cycle_time": np.round(cycle_time, 4),
            "ambient_humidity": np.round(ambient_humidity, 4),
            "firmware_mode": firmware_mode.astype(int),
            "line_region": line_region,
            "shift_band": shift_band,
        }
    )
    df.loc[rng.random(size=n) < miss_pressure_rate, "pressure_delta"] = np.nan
    df.loc[rng.random(size=n) < miss_humidity_rate, "ambient_humidity"] = np.nan
    df.loc[rng.random(size=n) < miss_shift_rate, "shift_band"] = np.nan
    return df, y


def _build_model(seed: int) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                FEATURE_NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                FEATURE_CATEGORICAL,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )


def _score_and_attach(
    model: Pipeline,
    df: pd.DataFrame,
    y_true: np.ndarray,
    *,
    labels_available: bool,
) -> pd.DataFrame:
    out = df.copy()
    probs = model.predict_proba(df)[:, 1]
    preds = (probs >= 0.5).astype(int)
    if labels_available:
        out["target"] = y_true
    else:
        out["target"] = np.nan
    out["prediction"] = preds
    out["probability"] = np.round(probs, 6)
    return out


def run_demo(out_dir: Path, seed: int = 20260101) -> dict[str, Any]:
    """Generate deterministic synthetic splits, evaluate all scenarios, and write reports."""
    data_dir = out_dir / "data"
    rep_dir = out_dir / "reports"
    win_dir = rep_dir / "windows"
    data_dir.mkdir(parents=True, exist_ok=True)
    win_dir.mkdir(parents=True, exist_ok=True)

    # Pre-registered default config with matching seed
    config = Config(seed=seed)
    config_path = out_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")

    rng = np.random.default_rng(seed)

    # 1. Train split (used ONLY to fit logistic regression once)
    train_x, train_y = _sample_window(rng, 1500, "baseline")
    model = _build_model(seed)
    model.fit(train_x, train_y)

    # 2. Separate reference baseline split (disjoint from train)
    base_x, base_y = _sample_window(rng, 800, "baseline")
    base_df = _score_and_attach(model, base_x, base_y, labels_available=True)
    base_csv = data_dir / "baseline.csv"
    base_df.to_csv(base_csv, index=False)

    # 3. Generate & evaluate incoming windows
    reports = []
    outcomes = []
    for spec in SCENARIOS:
        wx, wy = _sample_window(rng, spec.n_rows, spec.latent_scenario)
        wdf = _score_and_attach(model, wx, wy, labels_available=spec.labels_available)
        w_csv = data_dir / f"{spec.name}.csv"
        wdf.to_csv(w_csv, index=False)

        rep = compare_csv_files(base_csv, w_csv, config, window_name=spec.name)
        reports.append(rep)
        outcomes.append(
            summarize_window_outcome(
                rep,
                latent_scenario=spec.latent_scenario,
                expected_data_drift=spec.expected_data_drift,
                expected_performance_drop=spec.expected_performance_drop,
            )
        )

        # Write individual window reports
        (win_dir / f"{spec.name}.json").write_text(render_json(rep), encoding="utf-8")
        (win_dir / f"{spec.name}.md").write_text(render_markdown(rep), encoding="utf-8")
        (win_dir / f"{spec.name}.html").write_text(render_html(rep), encoding="utf-8")

    # 4. Honest empirical evaluation against latent scenario labels
    stable = [
        (s, o) for s, o in zip(SCENARIOS, outcomes, strict=True) if s.latent_scenario == "stable"
    ]
    inj_drift = [
        (s, o) for s, o in zip(SCENARIOS, outcomes, strict=True) if s.expected_data_drift
    ]
    inj_miss = [
        (s, o) for s, o in zip(SCENARIOS, outcomes, strict=True) if s.expected_missingness_drift
    ]
    inj_perf = [
        (s, o) for s, o in zip(SCENARIOS, outcomes, strict=True) if s.expected_performance_drop
    ]
    unlabeled = [
        (s, o) for s, o in zip(SCENARIOS, outcomes, strict=True) if not s.labels_available
    ]

    evaluation: dict[str, Any] = {
        "seed": seed,
        "train_rows": len(train_x),
        "baseline_rows": len(base_df),
        "window_rows": 600,
        "thresholds_tuned_on_test": False,
        "n_stable_windows": len(stable),
        "stable_drift_false_positives": sum(
            1 for _, o in stable if o.data_drift_alert or o.missingness_alert
        ),
        "stable_perf_false_positives": sum(1 for _, o in stable if o.performance_alert),
        "n_injected_drift_windows": len(inj_drift),
        "injected_drift_detected": sum(
            1 for _, o in inj_drift if o.data_drift_alert or o.missingness_alert
        ),
        "n_injected_missingness_windows": len(inj_miss),
        "injected_missingness_detected": sum(1 for _, o in inj_miss if o.missingness_alert),
        "n_injected_perf_windows": len(inj_perf),
        "injected_perf_detected": sum(1 for _, o in inj_perf if o.performance_alert),
        "n_label_unavailable_windows": len(unlabeled),
        "label_unavailable_handled": sum(
            1 for _, o in unlabeled if o.n_labeled_current == 0 and not o.performance_alert
        ),
        "windows": [
            {
                "window_name": s.name,
                "latent_scenario": s.latent_scenario,
                "description": s.description,
                "overall_status": o.overall_status,
                "data_drift_alert": o.data_drift_alert,
                "missingness_alert": o.missingness_alert,
                "performance_alert": o.performance_alert,
                "expected_data_drift": s.expected_data_drift,
                "expected_missingness_drift": s.expected_missingness_drift,
                "expected_performance_drop": s.expected_performance_drop,
                "labels_available": s.labels_available,
                "max_numeric_ks": o.max_numeric_ks,
                "max_categorical_js": o.max_categorical_js,
                "max_missingness_delta": o.max_missingness_delta,
                "baseline_macro_f1": o.baseline_macro_f1,
                "current_macro_f1": o.current_macro_f1,
                "delta_macro_f1": o.delta_macro_f1,
                "baseline_accuracy": o.baseline_accuracy,
                "current_accuracy": o.current_accuracy,
                "baseline_brier": o.baseline_brier,
                "current_brier": o.current_brier,
                "baseline_roc_auc": o.baseline_roc_auc,
                "current_roc_auc": o.current_roc_auc,
            }
            for s, o in zip(SCENARIOS, outcomes, strict=True)
        ],
    }

    multi = build_multi_window_report(
        title="DriftQuarry — Synthetic Drift Observatory Demo",
        config=config,
        reports=reports,
        outcomes=outcomes,
        experiment_evaluation=evaluation,
    )

    (rep_dir / "observatory_report.json").write_text(render_json(multi), encoding="utf-8")
    (rep_dir / "observatory_report.md").write_text(render_multi_window_markdown(multi), encoding="utf-8")
    (rep_dir / "observatory_report.html").write_text(render_multi_window_html(multi), encoding="utf-8")
    (rep_dir / "experiment_summary.json").write_text(
        json.dumps(evaluation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return evaluation
