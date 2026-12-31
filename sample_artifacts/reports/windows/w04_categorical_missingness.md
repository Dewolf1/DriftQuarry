# DriftQuarry Report — `w04_categorical_missingness`

- **Overall Status**: `ALERT`
- **Alert Triggered**: `True` (data_drift=True, missingness=True, performance=False)
- **Samples**: baseline=800, current=600
- **BH FDR**: alpha=0.05, tests=11, rejected=2
- **Seed**: `20260101` | **Source rows exported**: `False`

## Summary

Data drift alert on 1 feature(s): line_region. Missingness shift alert on 1 feature(s): pressure_delta. Input data/missingness drift detected without material observed performance degradation. Shift may involve less influential features, a region where the model generalizes well, or a preserved underlying label mapping.

## Alert Reasons

- [data_drift] line_region: JS=0.399 >= 0.15, TVD=0.334, and BH adj p=8.327e-55 <= 0.05.
- [missingness] pressure_delta: Missing rate shifted by +21.2% (|delta|=21.2% >= 5.0%) and BH adj p=2.435e-33 <= 0.05.

## Ranked Feature Changes

| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `line_region` | categorical | js_distance | 0.399 | n/a | 7.57e-56 | 8.33e-55 | +0.0% | 800/600 | `drift_detected` | JS=0.399 >= 0.15, TVD=0.334, and BH adj p=8.327e-55 <= 0.05. |
| 2 | `pressure_delta` | numeric | ks_statistic | 0.055 | 0.029 (stable) | 0.3298 | 0.6003 | +21.2% | 778/456 | `stable` | KS=0.055 < 0.15, BH adj p=0.6003. |
| 3 | `vibration_rms` | numeric | ks_statistic | 0.054 | 0.013 (stable) | 0.2668 | 0.6003 | +0.0% | 800/600 | `stable` | KS=0.054 < 0.15, BH adj p=0.6003. |
| 4 | `firmware_mode` | numeric | ks_statistic | 0.047 | 0.000 (stable) | 0.4328 | 0.6003 | +0.0% | 800/600 | `stable` | KS=0.047 < 0.15, BH adj p=0.6003. |
| 5 | `cycle_time` | numeric | ks_statistic | 0.045 | 0.032 (stable) | 0.4792 | 0.6003 | +0.0% | 800/600 | `stable` | KS=0.045 < 0.15, BH adj p=0.6003. |
| 6 | `sensor_temp` | numeric | ks_statistic | 0.045 | 0.031 (stable) | 0.4912 | 0.6003 | +0.0% | 800/600 | `stable` | KS=0.045 < 0.15, BH adj p=0.6003. |
| 7 | `ambient_humidity` | numeric | ks_statistic | 0.042 | 0.022 (stable) | 0.5729 | 0.6302 | -0.9% | 778/589 | `stable` | KS=0.042 < 0.15, BH adj p=0.6302. |
| 8 | `shift_band` | categorical | js_distance | 0.017 | n/a | 0.7575 | 0.7575 | -0.8% | 770/582 | `stable` | JS=0.017 < 0.15, BH adj p=0.7575. |

## Performance Comparison

Baseline labeled n=800, Current labeled n=600 (bootstrap=250, CI=95%).

| Metric | Baseline | Current | Delta | Delta CI | Alert | Note |
|---|---:|---:|---:|---|---|---|
| `macro_f1` | 0.797 | 0.788 | -0.010 | [-0.056, +0.028] | no | Within threshold (delta=-0.010). |
| `accuracy` | 0.797 | 0.788 | -0.009 | [-0.056, +0.029] | no | Within threshold (delta=-0.009). |
| `precision` | 0.783 | 0.799 | +0.016 | [-0.046, +0.068] | no | Informational metric (no alert threshold configured). |
| `recall` | 0.811 | 0.759 | -0.053 | [-0.110, +0.004] | no | Informational metric (no alert threshold configured). |
| `roc_auc` | 0.875 | 0.863 | -0.012 | [-0.051, +0.019] | no | Within threshold (delta=-0.012). |
| `brier_score` | 0.144 | 0.151 | +0.007 | [-0.011, +0.030] | no | Within threshold (delta=+0.007). |

**Interpretation**: Input data/missingness drift detected without material observed performance degradation. Shift may involve less influential features, a region where the model generalizes well, or a preserved underlying label mapping.

## Validation Notes

- **[info]** `unseen_categories` (`line_region`): 1 unseen category value(s) in current: ['central_new']

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w04_categorical_missingness.csv` (`2fe729829f10d2e6…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
