"""Verify manual edge build placement without a runner or registry."""

import json
from pathlib import Path
import runpy
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
select_runner = runpy.run_path(str(ROOT / "scripts" / "select_edge_runner.py"))["select_runner"]
REPO = "frli4797/imap_sorting_hat"
MAIN = "refs/heads/main"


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
def test_selects_only_an_unambiguous_online_idle_runner(monkeypatch, runners, count, expected):
    def api(command, **kwargs):
        assert command == ["gh", "api", f"repos/{REPO}/actions/runners?name=nuc09&per_page=100"]
        assert kwargs["env"]["GH_TOKEN"] == "fixture-only"
        assert kwargs["timeout"] == 8
        return json.dumps({"total_count": count, "runners": runners})

    monkeypatch.setattr(subprocess, "check_output", api)
    assert select_runner("workflow_dispatch", MAIN, "", "prefer-nuc09", REPO, "fixture-only") == expected


@pytest.mark.parametrize("failure", [
    subprocess.CalledProcessError(1, ["gh", "api"]),
    subprocess.TimeoutExpired(["gh", "api"], 8),
    FileNotFoundError("gh"),
    "malformed JSON",
])
def test_api_failures_fall_back(monkeypatch, failure):
    def api(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "check_output", api)
    assert select_runner("workflow_dispatch", MAIN, "", "prefer-nuc09", REPO, "fixture-only") == "hosted"


@pytest.mark.parametrize(("event", "ref", "target_ref", "preference", "token", "expected"), [
    ("pull_request", "refs/pull/42/merge", "", "queue-nuc09", "fixture-only", "hosted"),
    ("pull_request_target", MAIN, "", "queue-nuc09", "fixture-only", "hosted"),
    ("push", MAIN, "", "queue-nuc09", "fixture-only", "hosted"),
    ("workflow_dispatch", "refs/heads/feature", "", "queue-nuc09", "fixture-only", "hosted"),
    ("workflow_dispatch", MAIN, "feature", "queue-nuc09", "fixture-only", "hosted"),
    ("workflow_dispatch", MAIN, "feature", "prefer-nuc09", "fixture-only", "hosted"),
    ("workflow_dispatch", MAIN, "", "hosted", "fixture-only", "hosted"),
    ("workflow_dispatch", MAIN, "", "prefer-nuc09", "", "hosted"),
    ("workflow_dispatch", MAIN, "", "queue-nuc09", "", "nuc09"),
    ("workflow_dispatch", MAIN, "", "invalid", "fixture-only", "hosted"),
])
def test_hosted_and_queue_options_do_not_query_inventory(monkeypatch, event, ref, target_ref,
                                                         preference, token, expected):
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: pytest.fail("API called"))
    assert select_runner(event, ref, target_ref, preference, REPO, token) == expected


def test_workflow_routes_only_manual_main_build_and_keeps_publish_gate():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "main.yaml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert inputs["build_runner"]["type"] == "choice"
    assert inputs["build_runner"]["default"] == "hosted"
    assert inputs["build_runner"]["options"] == ["hosted", "prefer-nuc09", "queue-nuc09"]
    selector = workflow["jobs"]["select-runner"]
    tests = workflow["jobs"]["test"]
    build = workflow["jobs"]["build"]
    manual_main = "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'"
    assert manual_main in selector["if"] and "!inputs.target_ref" in selector["if"]
    assert selector["runs-on"] == tests["runs-on"] == "ubuntu-latest"
    assert selector["needs"] == "test"
    assert build["needs"] == ["test", "select-runner"]
    assert "!cancelled() && needs.test.result == 'success'" in build["if"]
    assert "github.event_name == 'push' && github.ref == 'refs/heads/main'" in build["if"]
    assert "inputs.push_to_docker == 'true' || inputs.validate_build" in build["if"]
    assert build["runs-on"] == (
        "${{ fromJSON(" + manual_main + " && !inputs.target_ref && needs.select-runner.outputs.runner == 'nuc09' "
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
