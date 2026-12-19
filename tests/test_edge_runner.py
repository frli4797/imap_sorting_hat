"""Verify manual edge build placement without a runner or registry."""

import json
from pathlib import Path
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "main.yaml").read_text())
SELECT = WORKFLOW["jobs"]["test"]["steps"][-1]
INLINE_LOOKUP = SELECT["run"].split("\n", 1)[1].rsplit("\nPY", 1)[0]
LOOKUP_CODE = compile(INLINE_LOOKUP, ".github/workflows/main.yaml: runner lookup", "exec")
REPO = "frli4797/imap_sorting_hat"


@pytest.fixture
def select_runner():
    """Test the function from the actual workflow step without its output side effects."""
    namespace = {"__name__": "test_runner_lookup"}
    exec(LOOKUP_CODE, namespace)
    return namespace["select_runner"]


def online_runner(**overrides):
    """Provide the labels and status returned by GitHub for Nuc09."""
    return {
        "name": "nuc09", "status": "online", "busy": False,
        "labels": [{"name": "self-hosted"}, {"name": "Linux"}, {"name": "nuc09"}],
        **overrides,
    }


@pytest.mark.parametrize(("runners", "count", "expected"), [
    ([online_runner()], 1, "nuc09"),
    ([online_runner(busy=True)], 1, "hosted"),
    ([online_runner(status="offline")], 1, "hosted"),
    ([], 0, "hosted"),
    ([online_runner(), online_runner()], 2, "hosted"),
    ([online_runner()], 2, "hosted"),
    ([online_runner(name="other")], 1, "hosted"),
    ([online_runner(labels=[{"name": "nuc09"}])], 1, "hosted"),
    ([online_runner(busy="false")], 1, "hosted"),
    ([{"unexpected": "shape"}], 1, "hosted"),
])
def test_selects_only_an_unambiguous_online_idle_runner(monkeypatch, select_runner, runners, count, expected):
    def api(command, **kwargs):
        assert command == ["gh", "api", f"repos/{REPO}/actions/runners?name=nuc09&per_page=100"]
        assert kwargs["env"]["GH_TOKEN"] == "fixture-only"
        assert kwargs["timeout"] == 8
        return json.dumps({"total_count": count, "runners": runners})

    monkeypatch.setattr(subprocess, "check_output", api)
    assert select_runner(REPO, "fixture-only") == expected


@pytest.mark.parametrize("failure", [
    subprocess.CalledProcessError(1, ["gh", "api"]),
    subprocess.TimeoutExpired(["gh", "api"], 8),
    FileNotFoundError("gh"),
    "malformed JSON",
])
def test_api_failures_fall_back(monkeypatch, select_runner, failure):
    def api(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "check_output", api)
    assert select_runner(REPO, "fixture-only") == "hosted"


def test_missing_credential_does_not_query_inventory(monkeypatch, select_runner, tmp_path):
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: pytest.fail("API called"))
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_REPOSITORY", REPO)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("RUNNER_READ_TOKEN", raising=False)
    exec(LOOKUP_CODE, {"__name__": "__main__"})
    assert output.read_text() == "runner=hosted\n"


def test_workflow_routes_only_manual_main_build_and_keeps_publish_gate():
    inputs = WORKFLOW[True]["workflow_dispatch"]["inputs"]
    assert "build_runner" not in inputs
    assert inputs["allow_nuc09"]["type"] == "boolean"
    assert inputs["allow_nuc09"]["default"] is False
    assert set(WORKFLOW["jobs"]) == {"test", "build"}
    assert not (ROOT / "scripts" / "select_edge_runner.py").exists()
    tests = WORKFLOW["jobs"]["test"]
    build = WORKFLOW["jobs"]["build"]
    manual_main = "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'"
    assert SELECT["if"] == (
        manual_main + " && !inputs.target_ref && inputs.allow_nuc09"
        " && (inputs.validate_build || inputs.push_to_docker == 'true')"
    )
    assert SELECT["continue-on-error"] is True
    assert tests["steps"][-2]["name"] == "Report and require picker regressions"
    assert tests["runs-on"] == "ubuntu-latest"
    assert tests["outputs"] == {"build_runner": "${{ steps.select.outputs.runner }}"}
    assert build["needs"] == "test"
    assert "!cancelled() && needs.test.result == 'success'" in build["if"]
    assert "github.event_name == 'push' && github.ref == 'refs/heads/main'" in build["if"]
    assert "inputs.push_to_docker == 'true' || inputs.validate_build" in build["if"]
    assert build["runs-on"] == (
        "${{ fromJSON(" + manual_main + " && !inputs.target_ref && inputs.allow_nuc09 "
        "&& needs.test.outputs.build_runner == 'nuc09' "
        "&& '[\"self-hosted\",\"linux\",\"nuc09\"]' || '[\"ubuntu-latest\"]') }}"
    )
    steps = {step["name"]: step for step in build["steps"]}
    publish = steps["Build and push (main)"]
    validation = steps["Build both platforms without publishing"]
    assert publish["if"] == "github.event.inputs.validate_build != 'true'"
    assert validation["if"] == "github.event.inputs.validate_build == 'true'"
    assert publish["with"]["platforms"] == validation["with"]["platforms"] == "linux/amd64,linux/arm64"
    assert publish["with"]["push"] is True
    assert validation["with"]["push"] is False
    assert steps["Upload the main push image record"]["if"] == (
        "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    )
