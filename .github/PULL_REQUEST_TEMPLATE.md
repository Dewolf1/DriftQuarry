## Summary

<!-- Briefly explain what changed and why. Reference the problem, limitation, or edge case this addresses. -->

Related issue(s): <!-- e.g., Closes #12 -->

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue or edge case)
- [ ] Statistical / metric change (`drift.py`, `performance.py`, `pipeline.py`)
- [ ] Validation / safety / config change (`validation.py`, `config.py`, `windowing.py`)
- [ ] Reporting / CLI change (`reporting.py`, `cli.py`)
- [ ] Documentation or contributor workflow (`README.md`, `CONTRIBUTING.md`, `docs/`)
- [ ] Tests only
- [ ] Refactor (no intended behavioral change)

## Statistical & Privacy Checklist

<!-- Check all that apply; write N/A inline for items unaffected by this PR. -->

- [ ] Effect sizes, sample counts, uncertainty, and test assumptions are preserved (no alerts on p-value alone).
- [ ] Undefined, insufficient-data, or invalid-assumption states are reported explicitly (no fabricated metrics).
- [ ] Missingness shift remains separated from numeric/categorical value drift; no causal claim from covariate drift alone.
- [ ] Default thresholds (`configs/default.yaml`) were **not** tuned against synthetic demo test windows.
- [ ] Raw source rows are never exported (`include_source_rows: true` remains rejected); canary privacy test passes.
- [ ] Only deterministic synthetic data is used in code, tests, fixtures, and PR examples (no real, private, personal, medical, or financial data).
- [ ] No serialized/executable model loading (`.pkl`, `.joblib`, `.pt`, `.onnx`, etc.) and no external network/JS/CSS/CDN assets added.
- [ ] Explicit seeds and byte-identical report determinism (JSON, Markdown, HTML) are preserved.

## Verification & Testing

- [ ] Added or updated unit/regression tests covering the change and relevant edge cases.
- [ ] `ruff check src tests`
- [ ] `mypy src/driftquarry`
- [ ] `pytest`
- [ ] `driftquarry demo --out-dir /tmp/driftquarry-ci-demo`

### Observed Results

<!-- Paste concise command results (exact pass counts, lint/typecheck status, demo output summary). -->

```text
ruff check src tests:
mypy src/driftquarry:
pytest:
driftquarry demo:
```

## Documentation & Repo Hygiene

- [ ] Updated `README.md`, `CONTRIBUTING.md`, or `docs/` if CLI flags, exit codes, thresholds, schemas, or limitations changed.
- [ ] No secrets, credentials, virtualenvs, caches, or generated scratch directories (`demo-out/`, `independent-demo-out/`, etc.) are committed.

## Limitations & Follow-Ups

<!-- Clearly state what this PR does NOT solve, verify, or audit. -->
