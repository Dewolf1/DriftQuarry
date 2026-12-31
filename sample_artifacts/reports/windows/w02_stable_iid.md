# DriftQuarry Report — `w02_stable_iid`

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
| 1 | `line_region` | categorical | js_distance | 0.077 | n/a | 0.0098 | 0.1073 | +0.0% | 800/600 | `stable` | JS=0.077 < 0.15, BH adj p=0.1073. |
| 2 | `pressure_delta` | numeric | ks_statistic | 0.043 | 0.020 (stable) | 0.5393 | 1.0000 | -0.2% | 778/585 | `stable` | KS=0.043 < 0.15, BH adj p=1. |
| 3 | `shift_band` | categorical | js_distance | 0.043 | n/a | 0.1832 | 1.0000 | -0.2% | 770/579 | `stable` | JS=0.043 < 0.15, BH adj p=1. |
| 4 | `cycle_time` | numeric | ks_statistic | 0.041 | 0.036 (stable) | 0.6041 | 1.0000 | +0.0% | 800/600 | `stable` | KS=0.041 < 0.15, BH adj p=1. |
| 5 | `vibration_rms` | numeric | ks_statistic | 0.034 | 0.018 (stable) | 0.8185 | 1.0000 | +0.0% | 800/600 | `stable` | KS=0.034 < 0.15, BH adj p=1. |
| 6 | `sensor_temp` | numeric | ks_statistic | 0.032 | 0.034 (stable) | 0.8621 | 1.0000 | +0.0% | 800/600 | `stable` | KS=0.032 < 0.15, BH adj p=1. |
| 7 | `ambient_humidity` | numeric | ks_statistic | 0.025 | 0.017 (stable) | 0.9803 | 1.0000 | -0.4% | 778/586 | `stable` | KS=0.025 < 0.15, BH adj p=1. |
| 8 | `firmware_mode` | numeric | ks_statistic | 0.008 | 0.000 (stable) | 1.0000 | 1.0000 | +0.0% | 800/600 | `stable` | KS=0.008 < 0.15, BH adj p=1. |

## Performance Comparison

Baseline labeled n=800, Current labeled n=600 (bootstrap=250, CI=95%).

| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |
|---|---:|---:|---:|---|---|---|
| `macro_f1` | 0.797 | 0.808 | +0.011 | [-0.030, +0.057] | no | Within threshold (delta=+0.011). |
| `accuracy` | 0.797 | 0.808 | +0.011 | [-0.030, +0.058] | no | Within threshold (delta=+0.011). |
| `precision` | 0.783 | 0.795 | +0.012 | [-0.044, +0.070] | no | Informational metric (no alert threshold configured). |
| `recall` | 0.811 | 0.834 | +0.023 | [-0.033, +0.083] | no | Informational metric (no alert threshold configured). |
| `roc_auc` | 0.875 | 0.892 | +0.017 | [-0.017, +0.054] | no | Within threshold (delta=+0.017). |
| `brier_score` | 0.144 | 0.134 | -0.010 | [-0.031, +0.010] | no | Within threshold (delta=-0.010). |

**Interpretation**: No material input drift or observed performance degradation detected under the configured pre-registered thresholds.

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w02_stable_iid.csv` (`8c53151c4cc7a601…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
