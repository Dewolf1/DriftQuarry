# DriftQuarry Report — `w03_covariate_shift`

- **Overall Status**: `ALERT`
- **Alert Triggered**: `True` (data_drift=True, missingness=False, performance=False)
- **Samples**: baseline=800, current=600
- **BH FDR**: alpha=0.05, tests=11, rejected=3
- **Seed**: `20260101` | **Source rows exported**: `False`

## Summary

Data drift alert on 3 feature(s): ambient_humidity, cycle_time, pressure_delta. Input data/missingness drift detected without material observed performance degradation. Shift may involve less influential features, a region where the model generalizes well, or a preserved underlying label mapping.

## Alert Reasons

- [data_drift] ambient_humidity: KS=0.437 >= 0.15 and BH adj p=4.734e-57 <= 0.05; PSI=1.087 (major).
- [data_drift] cycle_time: KS=0.354 >= 0.15 and BH adj p=7.695e-38 <= 0.05; PSI=0.702 (major).
- [data_drift] pressure_delta: KS=0.280 >= 0.15 and BH adj p=4.811e-23 <= 0.05; PSI=0.497 (major).

## Ranked Feature Changes

| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `ambient_humidity` | numeric | ks_statistic | 0.437 | 1.087 (major) | 4.30e-58 | 4.73e-57 | -0.9% | 778/589 | `drift_detected` | KS=0.437 >= 0.15 and BH adj p=4.734e-57 <= 0.05; PSI=1.087 (major). |
| 2 | `cycle_time` | numeric | ks_statistic | 0.354 | 0.702 (major) | 1.40e-38 | 7.69e-38 | +0.0% | 800/600 | `drift_detected` | KS=0.354 >= 0.15 and BH adj p=7.695e-38 <= 0.05; PSI=0.702 (major). |
| 3 | `pressure_delta` | numeric | ks_statistic | 0.280 | 0.497 (major) | 1.31e-23 | 4.81e-23 | -0.4% | 778/586 | `drift_detected` | KS=0.280 >= 0.15 and BH adj p=4.811e-23 <= 0.05; PSI=0.497 (major). |
| 4 | `vibration_rms` | numeric | ks_statistic | 0.058 | 0.017 (stable) | 0.1937 | 0.4261 | +0.0% | 800/600 | `stable` | KS=0.058 < 0.15, BH adj p=0.4261. |
| 5 | `firmware_mode` | numeric | ks_statistic | 0.044 | 0.008 (stable) | 0.5155 | 0.7088 | +0.0% | 800/600 | `stable` | KS=0.044 < 0.15, BH adj p=0.7088. |
| 6 | `line_region` | categorical | js_distance | 0.036 | n/a | 0.4711 | 0.7088 | +0.0% | 800/600 | `stable` | JS=0.036 < 0.15, BH adj p=0.7088. |
| 7 | `sensor_temp` | numeric | ks_statistic | 0.030 | 0.011 (stable) | 0.9004 | 0.9905 | +0.0% | 800/600 | `stable` | KS=0.030 < 0.15, BH adj p=0.9905. |
| 8 | `shift_band` | categorical | js_distance | 0.002 | n/a | 0.9954 | 0.9954 | -1.7% | 770/588 | `stable` | JS=0.002 < 0.15, BH adj p=0.9954. |

## Performance Comparison

Baseline labeled n=800, Current labeled n=600 (bootstrap=250, CI=95%).

| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |
|---|---:|---:|---:|---|---|---|
| `macro_f1` | 0.797 | 0.789 | -0.009 | [-0.054, +0.032] | no | Within threshold (delta=-0.009). |
| `accuracy` | 0.797 | 0.790 | -0.007 | [-0.051, +0.034] | no | Within threshold (delta=-0.007). |
| `precision` | 0.783 | 0.778 | -0.005 | [-0.060, +0.051] | no | Informational metric (no alert threshold configured). |
| `recall` | 0.811 | 0.833 | +0.022 | [-0.036, +0.079] | no | Informational metric (no alert threshold configured). |
| `roc_auc` | 0.875 | 0.886 | +0.012 | [-0.022, +0.047] | no | Within threshold (delta=+0.012). |
| `brier_score` | 0.144 | 0.139 | -0.004 | [-0.025, +0.016] | no | Within threshold (delta=-0.004). |

**Interpretation**: Input data/missingness drift detected without material observed performance degradation. Shift may involve less influential features, a region where the model generalizes well, or a preserved underlying label mapping.

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w03_covariate_shift.csv` (`cc506fd5e2cdc947…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
