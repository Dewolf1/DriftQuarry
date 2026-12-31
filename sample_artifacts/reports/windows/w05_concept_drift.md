# DriftQuarry Report — `w05_concept_drift`

- **Overall Status**: `ALERT`
- **Alert Triggered**: `True` (data_drift=False, missingness=False, performance=True)
- **Samples**: baseline=800, current=600
- **BH FDR**: alpha=0.05, tests=11, rejected=0
- **Seed**: `20260101` | **Source rows exported**: `False`

## Summary

Performance degradation alert (4 metric(s)). Observed performance degradation occurred with limited marginal input shift. Consistent with possible label-mapping/concept change, label noise, unmeasured features, or multivariate interaction shift — not proven from marginal tests alone.

## Alert Reasons

- [performance] macro_f1 dropped by 0.527 (>= 0.05; delta=-0.527, CI [-0.572, -0.481]).
- [performance] accuracy dropped by 0.526 (>= 0.05; delta=-0.526, CI [-0.569, -0.481]).
- [performance] roc_auc dropped by 0.695 (>= 0.05; delta=-0.695, CI [-0.733, -0.658]).
- [performance] brier_score worsened (increased) by 0.376 (>= 0.05; delta=+0.376, CI [+0.351, +0.408]).

## Ranked Feature Changes

| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `vibration_rms` | numeric | ks_statistic | 0.057 | 0.035 (stable) | 0.2069 | 0.9762 | +0.0% | 800/600 | `stable` | KS=0.057 < 0.15, BH adj p=0.9762. |
| 2 | `sensor_temp` | numeric | ks_statistic | 0.050 | 0.031 (stable) | 0.3383 | 0.9762 | +0.0% | 800/600 | `stable` | KS=0.050 < 0.15, BH adj p=0.9762. |
| 3 | `pressure_delta` | numeric | ks_statistic | 0.040 | 0.015 (stable) | 0.6510 | 0.9762 | +0.1% | 778/583 | `stable` | KS=0.040 < 0.15, BH adj p=0.9762. |
| 4 | `ambient_humidity` | numeric | ks_statistic | 0.031 | 0.018 (stable) | 0.8844 | 0.9762 | -0.4% | 778/586 | `stable` | KS=0.031 < 0.15, BH adj p=0.9762. |
| 5 | `cycle_time` | numeric | ks_statistic | 0.031 | 0.025 (stable) | 0.8820 | 0.9762 | +0.0% | 800/600 | `stable` | KS=0.031 < 0.15, BH adj p=0.9762. |
| 6 | `firmware_mode` | numeric | ks_statistic | 0.025 | 0.003 (stable) | 0.9762 | 0.9762 | +0.0% | 800/600 | `stable` | KS=0.025 < 0.15, BH adj p=0.9762. |
| 7 | `line_region` | categorical | js_distance | 0.025 | n/a | 0.7562 | 0.9762 | +0.0% | 800/600 | `stable` | JS=0.025 < 0.15, BH adj p=0.9762. |
| 8 | `shift_band` | categorical | js_distance | 0.024 | n/a | 0.5956 | 0.9762 | -0.8% | 770/582 | `stable` | JS=0.024 < 0.15, BH adj p=0.9762. |

## Performance Comparison

Baseline labeled n=800, Current labeled n=600 (bootstrap=250, CI=95%).

| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |
|---|---:|---:|---:|---|---|---|
| `macro_f1` | 0.797 | 0.271 | -0.527 | [-0.572, -0.481] | YES | macro_f1 dropped by 0.527 (>= 0.05; delta=-0.527, CI [-0.572, -0.481]). |
| `accuracy` | 0.797 | 0.272 | -0.526 | [-0.569, -0.481] | YES | accuracy dropped by 0.526 (>= 0.05; delta=-0.526, CI [-0.569, -0.481]). |
| `precision` | 0.783 | 0.292 | -0.491 | [-0.556, -0.432] | no | Informational metric (no alert threshold configured). |
| `recall` | 0.811 | 0.305 | -0.506 | [-0.569, -0.443] | no | Informational metric (no alert threshold configured). |
| `roc_auc` | 0.875 | 0.180 | -0.695 | [-0.733, -0.658] | YES | roc_auc dropped by 0.695 (>= 0.05; delta=-0.695, CI [-0.733, -0.658]). |
| `brier_score` | 0.144 | 0.520 | +0.376 | [+0.351, +0.408] | YES | brier_score worsened (increased) by 0.376 (>= 0.05; delta=+0.376, CI [+0.351, +0.408]). |

**Interpretation**: Observed performance degradation occurred with limited marginal input shift. Consistent with possible label-mapping/concept change, label noise, unmeasured features, or multivariate interaction shift — not proven from marginal tests alone.

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w05_concept_drift.csv` (`29155a4063989406…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
