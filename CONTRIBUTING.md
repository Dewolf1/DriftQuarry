# Contributing to DriftQuarry

Thank you for contributing to DriftQuarry! Contributions of all sizes are welcome: bug fixes, regression tests for edge cases, documentation clarity, and well-scoped statistical or reporting improvements.

If you are new to the repository, look for issues labeled `good first issue`. For larger changes to statistical methods, alert semantics, or configuration schemas, please open an issue to discuss the approach before writing a large pull request.

---

## Principles

- **Evidence over hype**: Treat statistics honestly. Every claim must be backed by effect sizes, sample counts, uncertainty intervals where applicable, and explicit test assumptions.
- **Local-first & CPU-light**: Keep dependencies minimal (`numpy`, `pandas`, `scipy`, `scikit-learn`, `PyYAML`). No cloud calls, telemetry, GPU requirements, or remote assets in HTML reports.
- **Deterministic & safe**: Use explicit seeds, enforce input bounds, refuse serialized/executable models, and never export raw source rows.
- **Synthetic data only**: Tests, demos, fixtures, and PR examples must use deterministic synthetic data.

---

## Development Workflow

### 1. Fork, clone, and branch

1. Fork the repository on GitHub.
2. Clone your fork locally and optionally add the upstream remote:

```bash
git clone https://github.com/<your-username>/DriftQuarry.git
cd DriftQuarry
git remote add upstream https://github.com/Dewolf1/DriftQuarry.git
```

3. Create a focused branch from `main`:

```bash
git checkout -b fix/short-description
# or
git checkout -b feat/short-description
```

### 2. Set up the local environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3. Make focused changes and add tests

- Keep pull requests small and single-purpose.
- Follow project conventions from `pyproject.toml`:
  - Python `>=3.12`.
  - `ruff`: `line-length = 100`, rules `E`, `F`, `I`, `W`, `B`, `UP`, `SIM` (`E501` ignored).
  - `mypy`: typed function definitions (`disallow_untyped_defs = true`, `check_untyped_defs = true`, `no_implicit_optional = true`, `warn_return_any = true`).
  - `pytest`: `--strict-markers`, tests live under `tests/`.
- Add or update unit/regression tests covering normal cases and boundary/degenerate inputs (e.g., empty/small samples, constant columns, all-missing columns, `±inf`, single-class labels, unseen categories, invalid configs).

### 4. Run the full verification suite

Run the same checks executed by `.github/workflows/ci.yml`:

```bash
ruff check src tests
mypy src/driftquarry
pytest
driftquarry demo --out-dir /tmp/driftquarry-ci-demo
```

If you run tests without installing the console script, prefix with `PYTHONPATH=src` and invoke `python -m pytest` or `python -m driftquarry`.

### 5. Commit and open a pull request

- Keep commits clear and focused; do not commit generated artifacts (e.g., `demo-out/`, `independent-demo-out/`), virtualenvs, caches, credentials, or datasets.
- Push your branch to your fork and open a pull request against `main` using the PR template checklist.
- Paste a concise summary of the exact verification results you observed (for example: test pass count, lint/typecheck status, demo smoke check outcome) and clearly note any limitations or untested edge cases.

---

## Statistical Rules

Changes touching `drift.py`, `performance.py`, `pipeline.py`, `config.py`, or `reporting.py` must follow these rules:

1. **Never alert on p-value alone**: Hypothesis-test alerts must be gated by minimum sample size (`min_sample_size`), configured effect-size thresholds (defaults: `KS >= 0.15`, `JS >= 0.15`, `|missingness Δ| >= 0.05`), and global Benjamini–Hochberg FDR correction (`alpha = 0.05` default) whenever a valid hypothesis test exists.
2. **Preserve explicit undefined and skipped states**: Never fabricate or silently coerce invalid metrics. Examples:
   - Chi-square tests must be marked `skipped` (with reason) when expected counts fail validity checks (`min_expected >= 1.0` and `>= 80%` of cells `>= 5.0`).
   - Performance metrics must be reported as `unavailable` when true labels or predictions are missing.
   - Preserve configured probability class spaces so single-class windows return explicit undefined ROC AUC instead of invalid `ok` scores.
   - Normalize clipped multiclass probability rows only when they fall within the configured sum tolerance; rows outside tolerance must remain invalid.
   - Constant numeric columns must report `status="degenerate_bins"` rather than dividing by zero.
3. **Separate signals cleanly**: Track missingness shifts separately from numeric and categorical value drift to avoid double-counting. Never claim concept drift is proven from covariate drift alone, or that stable marginals guarantee stable model performance.
4. **Handle non-finite and boundary inputs explicitly**: Count and flag `±inf` separately from finite numeric observations, deduplicate repeated quantile edges in PSI, and validate bounds strictly (`--seed` in `[0, 2**32 - 1]`, valid config keys/ranges).
5. **No threshold tuning on test windows**: Do not adjust `configs/default.yaml` thresholds to improve synthetic demo headline numbers. Any threshold change must be justified from first principles and documented clearly.
6. **Cross-check implementations**: Where possible, test statistical routines against standard reference implementations (e.g., `scipy.stats.false_discovery_control` for BH FDR, exact definitions for Brier score and binary/multiclass ROC AUC).
7. **State limitations plainly**: Document assumptions (such as IID bootstrap assumptions, marginal-only scope, or bin-count sensitivity) and avoid claiming real-world precision, sensitivity, or causation from synthetic tests.

---

## Privacy & Safety Rules

1. **Synthetic data only**: Never commit, attach, or embed private, scraped, proprietary, or real personal, medical, or financial datasets in code, tests, fixtures, docs, or PR comments.
2. **No raw source rows in reports**: Default reports must never export raw input rows. Preserve the config guardrail rejecting `include_source_rows: true`, and keep canary-value privacy tests passing.
3. **No serialized/executable model loading**: Continue refusing `.pkl`, `.pickle`, `.joblib`, `.pt`, `.onnx`, and similar executable/serialized model formats. Do not introduce `pickle`, `eval`, or untrusted deserialization.
4. **Offline & zero external assets**: Generated HTML reports must remain self-contained with inline SVG charts and zero external JS, CSS, font, or CDN references. Do not add network calls or telemetry.
5. **Strict determinism**: Pass explicit RNG seeds into randomized routines (bootstrap CIs, synthetic demo generation). Identical inputs and configuration must produce byte-identical JSON, Markdown, and HTML outputs.
6. **No secrets or clutter**: Never commit tokens, credentials, local paths containing private info, `.venv/`, `__pycache__/`, or temporary demo output directories.
