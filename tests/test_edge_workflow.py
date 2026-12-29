"""Verify the hosted edge build keeps its publishing and validation boundaries."""

import os
from pathlib import Path
import subprocess

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "main.yaml"


def test_edge_build_uses_hosted_runners_and_separates_validation_from_publication():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert set(jobs) == {"test", "build"}
    assert all(job["runs-on"] == "ubuntu-latest" for job in jobs.values())

    build = jobs["build"]
    assert build["needs"] == "test"
    assert "!inputs.tests_only" in build["if"]
    assert "needs.test.result == 'success'" in build["if"]
    assert "inputs.push_to_docker == 'true' || inputs.validate_build" in build["if"]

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


@pytest.mark.parametrize("tag", ["latest", "0.3.0", "0.3.0-rc.1", "smoke-test"])
def test_edge_tag_cannot_replace_a_release(tag, tmp_path):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["build"]["steps"]
    command = next(step["run"] for step in steps if step.get("id") == "vars")
    output = tmp_path / "output"
    env = dict(os.environ, GITHUB_OUTPUT=str(output), GITHUB_REF_NAME="main", EDGE_TAG_INPUT=tag)
    result = subprocess.run(["bash", "-e", "-c", command], env=env)
    if tag == "smoke-test":
        assert result.returncode == 0 and "edge_tag=smoke-test" in output.read_text()
    else:
        assert result.returncode != 0 and not output.exists()
