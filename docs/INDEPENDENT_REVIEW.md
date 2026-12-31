# DriftQuarry independent review — Dec 31, 2026

## Scope and reproduced defects

The focused Gemini Extra High pass added two regression tests but ended before it could complete edits because a headless command was not permitted. The coordinator reproduced both failures with `PYTHONPATH=src .venv/bin/python -m pytest -q` (23 passed, 2 failed), then made minimal fixes in `src/driftquarry/performance.py` and added a third regression test in `tests/test_performance.py`.

1. Single observed class with explicitly configured probability columns produced an invalid ROC AUC marked `ok` and discarded the other class's probability. Keep the configured probability class space and return an explicit undefined AUC when either class is absent.
2. Multiclass probability rows accepted within the configured sum tolerance crashed sklearn ROC AUC because the rows did not sum to exactly one. Normalize accepted, clipped rows before scoring; rows outside tolerance remain invalid.
3. A two-column probability map with both classes present needs binary AUC rather than scipy/sklearn's multiclass matrix path. Use the existing rank-based binary AUC for that case; regression test checks both ROC AUC and the two-class multiclass Brier definition.

## Verified results

- `PYTHONPATH=src .venv/bin/python -m pytest tests/test_performance.py -q` — 8 passed.
- `PYTHONPATH=src .venv/bin/python -m pytest -q` — 26 passed (23 original, 3 new).
- `.venv/bin/ruff check src tests` — all checks passed.
- `.venv/bin/mypy src/driftquarry` — no issues in 12 source files.
- `PYTHONPATH=src .venv/bin/python -m driftquarry demo --out-dir ./independent-demo-out --seed 20260101` — success, stable drift/performance false positives 0/2 each, injected drift 3/3, missingness 1/1, performance drop 1/1, label unavailable handled 1/1.

## Limitations

This is a focused performance-metric review plus the existing test and synthetic demo coverage, not a comprehensive statistical audit. Synthetic scenarios do not establish real-world precision, sensitivity, or causation; marginal tests cannot detect all multivariate changes. Low probability-coverage windows and rare-category bootstrap limits warrant further research. No external services, secrets, installations or publishing were involved. The original corpus and benchmark thresholds were not modified.
