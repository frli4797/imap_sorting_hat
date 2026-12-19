"""Verify the hosted edge build keeps its publishing and validation boundaries."""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "main.yaml"


def test_edge_build_uses_hosted_runners_and_separates_validation_from_publication():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    assert set(jobs) == {"test", "build"}
    assert all(job["runs-on"] == "ubuntu-latest" for job in jobs.values())

    build = jobs["build"]
    assert build["needs"] == "test"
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
