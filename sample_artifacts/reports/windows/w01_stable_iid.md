# DriftQuarry Report — `w01_stable_iid`

- **Overall Status**: `OK`
- **Alert Triggered**: `False` (data_drift=False, missingness=False, performance=False)
- **Samples**: baseline=800, current=600
- **BH FDR**: alpha=0.05, tests=11, rejected=0
- **Seed**: `20260101` | **Source rows exported**: `False`

## Summary

No confirmed data drift, missingness, or performance alerts. No material input drift or observed performance degradation detected under the configured pre-registered thresholds.

## Ranked Feature Changes

| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `line_region` | categorical | js_distance | 0.055 | n/a | 0.1215 | 0.9245 | +0.0% | 800/600 | `stable` | JS=0.055 < 0.15, BH adj p=0.9245. |
| 2 | `ambient_humidity` | numeric | ks_statistic | 0.048 | 0.025 (stable) | 0.4202 | 0.9245 | -0.1% | 778/584 | `stable` | KS=0.048 < 0.15, BH adj p=0.9245. |
| 3 | `cycle_time` | numeric | ks_statistic | 0.042 | 0.037 (stable) | 0.5783 | 0.9882 | +0.0% | 800/600 | `stable` | KS=0.042 < 0.15, BH adj p=0.9882. |
| 4 | `sensor_temp` | numeric | ks_statistic | 0.035 | 0.040 (stable) | 0.7831 | 0.9882 | +0.0% | 800/600 | `stable` | KS=0.035 < 0.15, BH adj p=0.9882. |
| 5 | `pressure_delta` | numeric | ks_statistic | 0.033 | 0.010 (stable) | 0.8446 | 0.9882 | -0.8% | 778/588 | `stable` | KS=0.033 < 0.15, BH adj p=0.9882. |
| 6 | `shift_band` | categorical | js_distance | 0.032 | n/a | 0.3950 | 0.9245 | -0.9% | 770/583 | `stable` | JS=0.032 < 0.15, BH adj p=0.9245. |
| 7 | `vibration_rms` | numeric | ks_statistic | 0.027 | 0.006 (stable) | 0.9522 | 0.9882 | +0.0% | 800/600 | `stable` | KS=0.027 < 0.15, BH adj p=0.9882. |
| 8 | `firmware_mode` | numeric | ks_statistic | 0.024 | 0.002 (stable) | 0.9882 | 0.9882 | +0.0% | 800/600 | `stable` | KS=0.024 < 0.15, BH adj p=0.9882. |

## Performance Comparison

Baseline labeled n=800, Current labeled n=600 (bootstrap=250, CI=95%).

| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |
|---|---:|---:|---:|---|---|---|
| `macro_f1` | 0.797 | 0.780 | -0.018 | [-0.060, +0.025] | no | Within threshold (delta=-0.018). |
| `accuracy` | 0.797 | 0.780 | -0.017 | [-0.060, +0.025] | no | Within threshold (delta=-0.017). |
| `precision` | 0.783 | 0.768 | -0.015 | [-0.075, +0.039] | no | Informational metric (no alert threshold configured). |
| `recall` | 0.811 | 0.804 | -0.007 | [-0.065, +0.056] | no | Informational metric (no alert threshold configured). |
| `roc_auc` | 0.875 | 0.860 | -0.015 | [-0.054, +0.023] | no | Within threshold (delta=-0.015). |
| `brier_score` | 0.144 | 0.152 | +0.009 | [-0.012, +0.030] | no | Within threshold (delta=+0.009). |

**Interpretation**: No material input drift or observed performance degradation detected under the configured pre-registered thresholds.

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w01_stable_iid.csv` (`21715e81041d5b87…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
