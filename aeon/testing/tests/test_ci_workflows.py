"""Tests for aeon CI workflow configuration."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import yaml

from aeon.testing.testing_config import _get_pr_subsample_index
from aeon.utils.validation._dependencies import _check_soft_dependencies

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def test_pr_subsample_covers_pr_pytest_matrix():
    """Test that PR runs test all estimators on each OS and Python version.

    Reads the pytest job matrix from the PR workflow, so this fails if the workflow
    OS or Python versions change without updating _get_pr_subsample_index.
    """
    # workflow files are not shipped with the package, only test a repository checkout
    if not (REPO_ROOT / ".github").exists():
        pytest.skip("Tests are not being run from a repository checkout.")

    workflow = REPO_ROOT / ".github" / "workflows" / "pr_pytest.yml"
    assert workflow.exists(), f"PR pytest workflow not found at {workflow}."

    with open(workflow, encoding="utf-8") as f:
        workflow_config = yaml.safe_load(f)

    try:
        matrix = workflow_config["jobs"]["pytest"]["strategy"]["matrix"]
        runners = matrix["os"]
        versions = matrix["python-version"]
    except (KeyError, TypeError) as e:
        raise AssertionError(
            f"Could not find the pytest job OS and Python version matrix in "
            f"{workflow.name}."
        ) from e

    # matrix entries which are removed when running with PR testing
    pr_excludes = [e for e in matrix.get("exclude", []) if e.get("pr-testing") is True]

    runner_systems = {"ubuntu": "Linux", "macos": "Darwin", "windows": "Windows"}
    os_indices = {}
    version_indices = {}
    for runner in runners:
        os_str = [s for r, s in runner_systems.items() if runner.lower().startswith(r)]
        assert len(os_str) == 1, f"Unknown OS for runner {runner} in {workflow.name}."

        for version in versions:
            if any(
                e.get("os", runner) == runner
                and e.get("python-version", version) == version
                for e in pr_excludes
            ):
                continue

            i = _get_pr_subsample_index(int(str(version).split(".")[1]), os_str[0])
            os_indices.setdefault(runner, set()).add(i)
            version_indices.setdefault(version, set()).add(i)

    for name, indices in list(os_indices.items()) + list(version_indices.items()):
        assert indices == {0, 1, 2}, (
            f"PR runs for {name} in {workflow.name} only test estimator subsamples "
            f"{sorted(indices)}, update _get_pr_subsample_index so that every "
            f"subsample is tested on each OS and Python version."
        )


def _job_runs_on_linux(job_config):
    """Check whether a GitHub Actions job can execute on a Linux runner."""
    runs_on = job_config.get("runs-on", "")
    if isinstance(runs_on, str) and "ubuntu" in runs_on.lower():
        return True

    matrix = job_config.get("strategy", {}).get("matrix", {})
    os_list = matrix.get("os", [])
    return any("ubuntu" in str(r).lower() for r in os_list)


def test_linux_workflows_use_cpu_all_extras_and_safe_swap():
    """Test Linux CI jobs use cpu_all_extras and disable zram when configuring swap."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    if not workflows_dir.exists():
        pytest.skip("Tests are not being run from a repository checkout.")

    for workflow in sorted(workflows_dir.glob("*.yml")):
        with open(workflow, encoding="utf-8") as f:
            workflow_config = yaml.safe_load(f)

        for job_name, job_config in workflow_config.get("jobs", {}).items():
            if not isinstance(job_config, dict) or not _job_runs_on_linux(job_config):
                continue

            for step in job_config.get("steps", []):
                if not isinstance(step, dict):
                    continue

                step_if = str(step.get("if", ""))
                if step_if == "runner.os == 'Windows'":
                    continue

                cmd = (
                    str(step.get("run", ""))
                    + " "
                    + str(step.get("with", {}).get("command", ""))
                )
                assert "all_extras" not in cmd, (
                    f"{workflow.name} job '{job_name}' installs all_extras directly "
                    f"on Linux without ./.github/actions/cpu_all_extras."
                )

                if step.get("name") == "Set swap space":
                    run_script = str(step.get("run", ""))
                    assert "swapoff -a" in run_script, (
                        f"{workflow.name} job '{job_name}' Set swap space step must "
                        f"disable all existing swap (including zram) via 'swapoff -a'."
                    )


@pytest.mark.skipif(
    not _check_soft_dependencies(["tensorflow", "keras"], severity="none"),
    reason="skip test if required soft dependency is not available",
)
def test_keras_session_teardown_clears_state():
    """Test conftest teardown clears Keras session state only when used."""
    conftest_path = REPO_ROOT / "conftest.py"
    if not conftest_path.exists():
        pytest.skip("Tests are not being run from a repository checkout.")

    spec = spec_from_file_location("_aeon_root_conftest", conftest_path)
    conftest_mod = module_from_spec(spec)
    spec.loader.exec_module(conftest_mod)

    import keras

    # Ensure clean starting state, then verify non-DL tests are a no-op.
    conftest_mod._clear_deep_learning_session("")
    assert (
        conftest_mod._clear_deep_learning_session(
            "aeon/classification/tests/test_dummy.py::test_dummy"
        )
        is False
    )

    # Creating Keras layers populates global state; teardown should clear and reset UIDs
    inp = keras.layers.Input(shape=(10, 1))
    out = keras.layers.Conv1D(filters=2, kernel_size=3)(inp)
    _ = keras.models.Model(inputs=inp, outputs=out)
    assert keras.backend.get_uid("conv1d") == 2

    assert (
        conftest_mod._clear_deep_learning_session(
            "aeon/networks/tests/test_cnn.py::test_cnn"
        )
        is True
    )
    assert keras.backend.get_uid("conv1d") == 1

    # Reset after get_uid probe above and verify ROCKETGPU nodeids trigger cleanup.
    conftest_mod._clear_deep_learning_session("")
    assert (
        conftest_mod._clear_deep_learning_session(
            "aeon/testing/tests/test_all_estimators.py::test[ROCKETGPU]"
        )
        is True
    )
