# Agent & Contributor Verification Guide (`skyborn-backend`)

This repository uses a unified Python + Rust quality toolchain enforced in `.github/workflows/ci.yml`.
Run the commands below locally to match CI checks before pushing.

## Style & Formatting Standards

- **Python**: Ruff is the single source of truth for linting, import sorting (`I`), and formatting at `line-length = 110` (configured in `pyproject.toml`).
- **Rust**: `cargo fmt` and `cargo clippy` (Tier 1 & Tier 2) are enforced on the workspace.
- Keep `src/`, `tests/`, and `tools/` free of `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ruff_cache/`, and `.mypy_cache/`.

## Pre-Commit Hooks

Install and run pre-commit hooks locally:

```bash
pre-commit install
pre-commit run --all-files
```

## Python Checks (Matches `hygiene-check`)

### Ruff Lint & Format

```bash
# Check lint and import sorting (CI gate)
ruff check --no-cache src tests tools

# Check formatting (CI gate)
ruff format --check --no-cache src tests tools

# Auto-fix lint/imports and format in place
ruff check --fix src tests tools
ruff format src tests tools
```

### Static Type Checking (Mypy — Python 3.10 & 3.12)

```bash
python3 -B -m mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir /dev/null src/skybornbackend tools
python3 -B -m mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir /dev/null src/skybornbackend tools
```

### Repository Guardrails & Duplication Check

```bash
# Privacy, lazy-import, naming, Dependabot, and timeout guardrails
python3 -B tools/check_ci_guardrails.py
python3 -B tools/check_ci_guardrails.py --self-test

# Include PR-diff checks against origin/main
python3 -B tools/check_ci_guardrails.py --base-ref origin/main

# Copy-paste duplication guard (CPD <= 4.0%)
python3 -B tools/check_ci_guardrails.py --cpd --cpd-threshold 4.0
```

The guardrail script uses only the Python standard library and verifies privacy/local-path hygiene, lazy import boundaries, naming rules, PR-diff safety checks, `.github/dependabot.yml` (`version: 2` with `cargo`, `pip`, and `github-actions` ecosystems), and workflow job timeouts:

- Every runnable GitHub Actions job under `.github/workflows/*.yml` and `.github/workflows/*.yaml` must declare an explicit positive integer `timeout-minutes` value of `60` or less.
- Reusable workflow caller jobs that declare `uses:` without `runs-on:` are exempt because GitHub Actions forbids `timeout-minutes` on caller jobs.

### GitHub Actions Workflow Lint

```bash
actionlint
```

## Rust Checks (Matches `rust-quality` & `rust-test`)

```bash
# Formatting
cargo fmt --all -- --check

# Rustdoc with warnings denied
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude skybornbackend-py --all-features --no-deps

# Clippy Tier 1 (all targets)
cargo clippy --workspace --all-targets --profile fast-test -- \
  -A clippy::all -D clippy::correctness -D clippy::suspicious \
  -D clippy::todo -D clippy::unimplemented -D clippy::disallowed_methods \
  -D clippy::undocumented_unsafe_blocks -D warnings

# Clippy Tier 2 (lib & bins)
cargo clippy --workspace --lib --bins --profile fast-test -- \
  -A clippy::all -D clippy::correctness -D clippy::suspicious \
  -D clippy::perf -D clippy::panic -D clippy::panic_in_result_fn \
  -D clippy::unwrap_used -D clippy::expect_used \
  -D clippy::checked_conversions -D clippy::undocumented_unsafe_blocks \
  -D clippy::todo -D clippy::unimplemented -D clippy::disallowed_methods \
  -D warnings

# Rust unit tests
cargo nextest run --cargo-profile fast-test --no-fail-fast --workspace --exclude skybornbackend-py
```

## Python Tests (Matches `python-test`)

Build the extension with `maturin` and run `pytest`:

```bash
maturin develop --profile fast-test
python3 -B -m pytest -o addopts= -p no:cacheprovider -q
```

## Diff-Aware Fast Verification

Run the diff-aware local verification planner (automatically selects Rust/Python checks based on changed files):

```bash
python3 -B tools/fast_verify.py
```
