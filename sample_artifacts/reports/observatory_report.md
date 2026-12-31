# DriftQuarry — Synthetic Drift Observatory Demo

- **Seed**: `20260101`
- **Baseline**: `baseline.csv` (n=800, features=8)
- **Windows evaluated**: 6
- **Source rows exported**: `false`

## Window Outcomes

| Window | Scenario | Status | Drift | Miss Δ | Perf Alert | Max KS | Max JS | Max Miss Δ | Macro-F1 (Base→Curr) | Brier | ROC AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `w01_stable_iid` | stable | `ok` | ok | ok | ok | 0.048 | 0.055 | 0.9% | 0.797 → 0.780 | 0.152 | 0.860 |
| `w02_stable_iid` | stable | `ok` | ok | ok | ok | 0.043 | 0.077 | 0.4% | 0.797 → 0.808 | 0.134 | 0.892 |
| `w03_covariate_shift` | covariate_shift | `alert` | ALERT | ok | ok | 0.437 | 0.036 | 1.7% | 0.797 → 0.789 | 0.139 | 0.886 |
| `w04_categorical_missingness` | categorical_missingness_shift | `alert` | ALERT | ALERT | ok | 0.055 | 0.399 | 21.2% | 0.797 → 0.788 | 0.151 | 0.863 |
| `w05_concept_drift` | concept_drift | `alert` | ok | ok | ALERT | 0.057 | 0.025 | 0.8% | 0.797 → 0.271 | 0.520 | 0.180 |
| `w06_label_unavailable` | label_unavailable | `alert` | ALERT | ok | n/a | 0.351 | 0.028 | 0.2% | unavailable | n/a | n/a |

## Synthetic Benchmark Evaluation

- **Stable windows false-positive rate (data drift)**: 0/2
- **Stable windows false-positive rate (performance)**: 0/2
- **Injected drift windows detected**: 3/3
- **Injected performance-drop windows detected**: 1/1
- **Label-unavailable windows handled safely**: 1/1

## Limitations

- Marginal drift tests (KS, PSI, JS, chi-square) do not detect multivariate correlation shifts.
- Statistical significance depends on sample size; DriftQuarry never alerts on p-value alone.
- Covariate drift does not prove concept drift, and stable marginal inputs do not guarantee stable accuracy.
- Bootstrap confidence intervals reflect sampling variability under IID draws within each window.
- No raw source rows are exported in reports by default.
