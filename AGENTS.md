# Agent Guidelines for skyborn-backend

## Verification and CI Guardrails

Run the repository CI guardrails before committing or opening a pull request:

```bash
python3 -B tools/check_ci_guardrails.py
```

When checking against a base branch or running copy-paste duplication checks, match `.github/workflows/ci.yml`:

```bash
python3 -B tools/check_ci_guardrails.py --base-ref origin/main
python3 -B tools/check_ci_guardrails.py --cpd --cpd-threshold 4.0
```

The guardrail script uses only the Python standard library and verifies privacy/local-path hygiene, lazy import boundaries, naming rules, PR-diff safety checks, and `.github/dependabot.yml` (`version: 2` with `cargo`, `pip`, and `github-actions` ecosystems).

## Python and Rust Checks

- Lint Python code with `ruff check --no-cache src tests tools`.
- Typecheck with `mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir /dev/null src/skybornbackend tools` (and `--python-version 3.12`).
- Use `python3 -B tools/fast_verify.py` for diff-aware verification routing.
