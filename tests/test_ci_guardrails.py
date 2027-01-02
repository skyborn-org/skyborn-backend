"""Offline unit tests for tools/check_ci_guardrails.py and tools/fast_verify.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_tool(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


guardrails = _load_tool("check_ci_guardrails", "tools/check_ci_guardrails.py")
fast_verify = _load_tool("fast_verify", "tools/fast_verify.py")


def test_lazy_imports_guard_enforces_optional_and_numpy_boundaries() -> None:
    assert guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/skybornbackend/__init__.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "import numpy as np\n",
        "src/skybornbackend/interp/regrid.py",
    )
    assert guardrails.check_lazy_imports_source(
        "import xarray as xr\n",
        "src/skybornbackend/interp/regrid.py",
    )
    assert not guardrails.check_lazy_imports_source(
        "def f():\n    import xarray as xr\n    return xr\n",
        "src/skybornbackend/interp/regrid.py",
    )


def test_privacy_scan_and_ramdisk_exemption(tmp_path: pathlib.Path) -> None:
    (tmp_path / "src" / "skybornbackend").mkdir(parents=True)
    (tmp_path / "tools").mkdir(parents=True)

    leaked = "/" + "Users/alice/work"
    (tmp_path / "src" / "skybornbackend" / "leak.py").write_text(f'PATH = "{leaked}"\n', encoding="utf-8")
    (tmp_path / "tools" / "with_ramdisk.sh").write_text(
        'VOLUME_PATH="' + "/" + 'Volumes/CargoRAM"\n', encoding="utf-8"
    )

    errs = guardrails.scan_privacy_and_local_paths(tmp_path)
    assert len(errs) == 1
    assert "src/skybornbackend/leak.py" in errs[0]


def test_filename_and_pr_diff_guards() -> None:
    assert guardrails.check_test_filename_issue_suffix("test_gridfill_42.py") is not None
    assert guardrails.check_test_filename_issue_suffix("test_ci_guardrails.py") is None

    assert guardrails.check_roadmap_stage_filename("phase2_interp.py") is not None
    assert guardrails.check_roadmap_stage_filename("ci_guardrails.py") is None

    assert guardrails.check_diff_added_line("rust/skyborn-core/src/lib.rs", "10", "#[allow(dead_code)]")
    assert guardrails.check_diff_added_line(
        "rust/skyborn-core/src/lib.rs", "10", "#[allow(clippy::unwrap_used)]"
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skyborn-core/src/lib.rs",
            "10",
            '#[expect(clippy::arithmetic_side_effects, reason = "bounded")]',
        )
        is None
    )
    assert guardrails.check_diff_added_line(
        "rust/skybornbackend-py/src/gridfill.rs", "20", "py.detach(|| work())"
    )
    assert (
        guardrails.check_diff_added_line("rust/skybornbackend-py/src/lib.rs", "20", "py.detach(|| work())")
        is None
    )
    assert guardrails.check_diff_added_line(
        "rust/skybornbackend-py/src/interp/regrid.rs", "29", "let s = src_lat.as_slice()?;"
    )
    assert guardrails.check_diff_added_line(
        "rust/skybornbackend-py/src/stats/lanczos.rs", "164", "let wy = weights_y.as_slice()?;"
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skybornbackend-py/src/lib.rs", "29", "Ok(Cow::Borrowed(arr.as_slice()?))"
        )
        is None
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skybornbackend-py/src/interp/regrid.rs", "29", "// let s = src_lat.as_slice()?;"
        )
        is None
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skybornbackend-py/src/gridfill.rs", "326", "let g_slice = grids.as_slice_mut()?;"
        )
        is None
    )
    assert (
        guardrails.check_diff_added_line(
            "rust/skyborn-interp/src/regrid.rs", "29", "let s = arr.as_slice()?;"
        )
        is None
    )


def test_scan_pr_diff_rejects_raw_as_slice_outside_lib_rs(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_diff = (
        "diff --git a/rust/skybornbackend-py/src/interp/regrid.rs b/rust/skybornbackend-py/src/interp/regrid.rs\n"
        "--- a/rust/skybornbackend-py/src/interp/regrid.rs\n"
        "+++ b/rust/skybornbackend-py/src/interp/regrid.rs\n"
        "@@ -28,0 +29,1 @@\n"
        "+    let s = src_lat.as_slice()?;\n"
    )
    monkeypatch.setattr(guardrails.subprocess, "check_output", lambda *a, **kw: bad_diff)
    errs = guardrails.scan_pr_diff(REPO_ROOT, "origin/main")
    assert len(errs) == 1
    assert "regrid.rs:29:" in errs[0]
    assert "borrow_1d_slice" in errs[0]

    ok_diff = (
        "diff --git a/rust/skybornbackend-py/src/lib.rs b/rust/skybornbackend-py/src/lib.rs\n"
        "--- a/rust/skybornbackend-py/src/lib.rs\n"
        "+++ b/rust/skybornbackend-py/src/lib.rs\n"
        "@@ -20,0 +21,1 @@\n"
        "+        Ok(Cow::Borrowed(arr.as_slice()?))\n"
    )
    monkeypatch.setattr(guardrails.subprocess, "check_output", lambda *a, **kw: ok_diff)
    assert guardrails.scan_pr_diff(REPO_ROOT, "origin/main") == []


def test_fast_verify_docs_and_python_plans() -> None:
    docs_plan = fast_verify.build_verification_plan(
        ["README.md", "assets/arch.svg", "legacy/README.md", "LICENSE"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert docs_plan.tier == "docs"
    assert not docs_plan.rust_quality
    assert not docs_plan.rust_test
    assert not docs_plan.type_check
    assert not docs_plan.python_test

    py_plan = fast_verify.build_verification_plan(
        ["src/skybornbackend/__init__.py", "tests/test_ci_guardrails.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert py_plan.tier == "L1"
    assert not py_plan.rust_quality
    assert not py_plan.rust_test
    assert py_plan.type_check
    assert py_plan.python_test
    assert py_plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert py_plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_fast_verify_crate_dag_and_github_output(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core_plan = fast_verify.build_verification_plan(
        ["rust/skyborn-core/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert core_plan.tier == "L2"
    assert core_plan.rust_crates == fast_verify.PURE_RUST_CRATES
    assert core_plan.rust_test_args == "--workspace --exclude skybornbackend-py"

    interp_plan = fast_verify.build_verification_plan(
        ["rust/skyborn-interp/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert interp_plan.rust_crates == ("skyborn-interp",)
    assert interp_plan.rust_test_args == "-p skyborn-interp"

    py_ext_plan = fast_verify.build_verification_plan(
        ["rust/skybornbackend-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert not py_ext_plan.rust_test
    assert py_ext_plan.rust_crates == ()
    assert py_ext_plan.clippy_targets == ("skybornbackend-py",)
    assert py_ext_plan.type_check
    assert py_ext_plan.python_test

    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")
    rc = fast_verify.main(
        ["--ci-plan", "--github-output", str(out_file), "--files", "src/skybornbackend/__init__.py"]
    )
    assert rc == 0
    raw = dict(line.split("=", 1) for line in out_file.read_text(encoding="utf-8").splitlines())
    assert raw["rust_quality"] == "false"
    assert raw["python_test"] == "true"
    assert json.loads(raw["rust_os_matrix"]) == ["ubuntu-24.04"]


def test_dependabot_config_guardrail(tmp_path: pathlib.Path) -> None:
    assert guardrails.scan_dependabot_config(REPO_ROOT) == []
    assert guardrails.scan_dependabot_config(tmp_path) == ["missing .github/dependabot.yml"]

    valid_yaml = (
        "version: 2\n"
        "updates:\n"
        '  - package-ecosystem: "cargo"\n'
        '  - package-ecosystem: "pip"\n'
        '  - package-ecosystem: "github-actions"\n'
    )
    assert guardrails.check_dependabot_config_text(valid_yaml) == []

    commented_yaml = (
        "# version: 2\n"
        "updates:\n"
        '  - package-ecosystem: "cargo"\n'
        '  # - package-ecosystem: "pip"\n'
        '  - package-ecosystem: "github-actions"\n'
    )
    errs = guardrails.check_dependabot_config_text(commented_yaml)
    assert any("version: 2" in err for err in errs)
    assert any("pip" in err for err in errs)


def test_workflow_job_timeouts_guard_valid_and_reusable_caller() -> None:
    wf = (
        "name: CI\n"
        "on: [push]\n"
        "jobs:\n"
        "  lint:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10  # inline comment\n"
        "    if: >-\n"
        "      github.event_name == 'push'\n"
        "    steps:\n"
        "      - run: |\n"
        "          echo 'timeout-minutes: 999'\n"
        "  reusable:\n"
        "    uses: skyborn-org/reusable/.github/workflows/check.yml@main\n"
        "    secrets: inherit\n"
    )
    assert guardrails.check_workflow_job_timeouts_source(wf, ".github/workflows/ci.yml") == []


def test_workflow_job_timeouts_guard_rejects_missing_and_invalid(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "broken.yml").write_text(
        "name: Broken\n"
        "jobs:\n"
        "  no_timeout:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - name: Step timeout alone is not enough\n"
        "        timeout-minutes: 5\n"
        "        run: echo hi\n"
        "  zero_timeout:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 0\n"
        "  excessive_timeout:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 61\n"
        "  quoted_timeout:\n"
        "    runs-on: ubuntu-24.04\n"
        '    timeout-minutes: "15"\n',
        encoding="utf-8",
    )
    (wf_dir / "extra.yaml").write_text(
        "name: Extra\njobs:\n  missing_yaml:\n    runs-on: ubuntu-latest\n",
        encoding="utf-8",
    )
    errs = guardrails.scan_workflow_job_timeouts(tmp_path)
    assert len(errs) == 5, errs
    assert any(".github/workflows/broken.yml:3:" in e and "no_timeout" in e for e in errs)
    assert any(".github/workflows/broken.yml:11:" in e and "zero_timeout" in e for e in errs)
    assert any(".github/workflows/broken.yml:14:" in e and "excessive_timeout" in e for e in errs)
    assert any(".github/workflows/broken.yml:17:" in e and "quoted_timeout" in e for e in errs)
    assert any(".github/workflows/extra.yaml:3:" in e and "missing_yaml" in e for e in errs)


def test_workflow_action_pins_accepts_sha_local_and_digest_docker() -> None:
    wf = (
        "name: CI\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 15\n"
        "    steps:\n"
        "      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7\n"
        '      - uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0" # v7\n'
        "      - uses: ./.github/actions/setup-env\n"
        f"      - uses: docker://alpine@sha256:{'a' * 64}\n"
        "      - run: |\n"
        "          uses: actions/checkout@v7\n"
        "  reusable:\n"
        "    uses: ./.github/workflows/shared.yml\n"
    )
    assert guardrails.check_workflow_action_pins_source(wf, ".github/workflows/ci.yml") == []


def test_workflow_action_pins_rejects_mutable_refs_and_unpinned_docker(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unpinned.yml").write_text(
        "name: Unpinned\n"
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - uses: actions/checkout@v7\n"
        "      - uses: pypa/gh-action-pypi-publish@release/v1\n"
        "      - uses: actions/setup-python@3D3C42E5AAC5BA805825DA76410C181273BA90B1\n"
        "      - uses: docker://alpine:3.20\n",
        encoding="utf-8",
    )
    (wf_dir / "extra.yaml").write_text(
        "name: Extra\njobs:\n  call:\n    uses: org/repo/.github/workflows/reusable.yml@main\n",
        encoding="utf-8",
    )
    errs = guardrails.scan_workflow_action_pins(tmp_path)
    assert len(errs) == 5, errs
    assert any(
        ".github/workflows/unpinned.yml:7:" in e
        and "actions/checkout@v7" in e
        and "<owner>/<repo>@<40-hex-sha> # <version>" in e
        for e in errs
    )
    assert any(".github/workflows/unpinned.yml:8:" in e and "release/v1" in e for e in errs)
    assert any(".github/workflows/unpinned.yml:9:" in e for e in errs)
    assert any(".github/workflows/unpinned.yml:10:" in e and "docker://alpine:3.20" in e for e in errs)
    assert any(".github/workflows/extra.yaml:4:" in e and "reusable.yml@main" in e for e in errs)
    assert guardrails.scan_workflow_action_pins(REPO_ROOT) == []


def test_workflow_supply_chain_guard_accepts_pinned_workflows(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "pinned.yml").write_text(
        "name: Pinned\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:8b07e7e2\n"
        "          curl --proto '=https' --tlsv1.2 -sSfL -o /tmp/a.tgz https://example.com/a.tgz\n"
        "          printf '%s  %s\\n' \"$SHA\" /tmp/a.tgz | sha256sum -c -\n"
        "          gh release download v1.7.12 --repo rhysd/actionlint --pattern '*.tar.gz'\n",
        encoding="utf-8",
    )
    assert guardrails.scan_workflow_supply_chain(tmp_path) == []


def test_workflow_supply_chain_guard_rejects_unpinned_and_piped_downloads(tmp_path: pathlib.Path) -> None:
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "unsafe.yml").write_text(
        "name: Unsafe\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        "          docker pull quay.io/pypa/manylinux_2_28_x86_64:latest\n"
        "          curl --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n"
        "          wget -qO- https://example.com/install.sh \\\n"
        "            | bash\n"
        "          gh release download --repo rhysd/actionlint --pattern '*_linux_amd64.tar.gz'\n",
        encoding="utf-8",
    )
    errs = guardrails.scan_workflow_supply_chain(tmp_path)
    assert len(errs) == 4, errs
    assert any(":8:" in e and ":latest" in e for e in errs)
    assert any(":9:" in e and "curl/wget" in e for e in errs)
    assert any(":10:" in e and "curl/wget" in e for e in errs)
    assert any(":12:" in e and "gh release download" in e for e in errs)
