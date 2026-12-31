# DriftQuarry Report — `w06_label_unavailable`

- **Overall Status**: `ALERT`
- **Alert Triggered**: `True` (data_drift=True, missingness=False, performance=False)
- **Samples**: baseline=800, current=600
- **BH FDR**: alpha=0.05, tests=11, rejected=2
- **Seed**: `20260101` | **Source rows exported**: `False`

## Summary

Data drift alert on 2 feature(s): sensor_temp, ambient_humidity. Input data/missingness drift detected, but ground-truth labels are unavailable in the current window. Model performance impact cannot be determined yet.

## Alert Reasons

- [data_drift] sensor_temp: KS=0.351 >= 0.15 and BH adj p=5.446e-37 <= 0.05; PSI=0.684 (major).
- [data_drift] ambient_humidity: KS=0.333 >= 0.15 and BH adj p=1.515e-32 <= 0.05; PSI=0.619 (major).

## Ranked Feature Changes

| Rank | Feature | Type | Metric | Effect | PSI | Raw p | BH Adj p | Miss Δ | n (Base/Curr) | Status | Reason |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `sensor_temp` | numeric | ks_statistic | 0.351 | 0.684 (major) | 4.95e-38 | 5.45e-37 | +0.0% | 800/600 | `drift_detected` | KS=0.351 >= 0.15 and BH adj p=5.446e-37 <= 0.05; PSI=0.684 (major). |
| 2 | `ambient_humidity` | numeric | ks_statistic | 0.333 | 0.619 (major) | 2.75e-33 | 1.52e-32 | -0.1% | 778/584 | `drift_detected` | KS=0.333 >= 0.15 and BH adj p=1.515e-32 <= 0.05; PSI=0.619 (major). |
| 3 | `vibration_rms` | numeric | ks_statistic | 0.053 | 0.026 (stable) | 0.2751 | 0.9396 | +0.0% | 800/600 | `stable` | KS=0.053 < 0.15, BH adj p=0.9396. |
| 4 | `cycle_time` | numeric | ks_statistic | 0.046 | 0.046 (stable) | 0.4557 | 0.9396 | +0.0% | 800/600 | `stable` | KS=0.046 < 0.15, BH adj p=0.9396. |
| 5 | `pressure_delta` | numeric | ks_statistic | 0.045 | 0.023 (stable) | 0.4952 | 0.9396 | -0.1% | 778/584 | `stable` | KS=0.045 < 0.15, BH adj p=0.9396. |
| 6 | `firmware_mode` | numeric | ks_statistic | 0.028 | 0.000 (stable) | 0.9395 | 0.9396 | +0.0% | 800/600 | `stable` | KS=0.028 < 0.15, BH adj p=0.9396. |
| 7 | `line_region` | categorical | js_distance | 0.028 | n/a | 0.6865 | 0.9396 | +0.0% | 800/600 | `stable` | JS=0.028 < 0.15, BH adj p=0.9396. |
| 8 | `shift_band` | categorical | js_distance | 0.008 | n/a | 0.9396 | 0.9396 | -0.2% | 770/579 | `stable` | JS=0.008 < 0.15, BH adj p=0.9396. |

## Performance Comparison

Unavailable: Label column is present but contains 0 non-missing true labels.

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.

## Manifest

- Baseline: `baseline.csv` (`e9671820bebd1c0b…`)
- Current: `w06_label_unavailable.csv` (`103f11433f47af13…`)
- Config SHA-256: `cb29f0a7183641bb…`
- DriftQuarry `0.1.0` / Python `3.12.12`
