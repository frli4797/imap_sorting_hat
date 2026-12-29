"""Exercise the release workflow's actual tag policy without Docker or credentials."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_release_builds_only_the_tested_revision_once():
    jobs = yaml.safe_load((WORKFLOWS / "release.yml").read_text())["jobs"]
    assert jobs["test"]["uses"] == "./.github/workflows/main.yaml"
    assert jobs["test"]["with"]["tests_only"] is True
    assert jobs["release"]["needs"] == "test"
    steps = jobs["release"]["steps"]
    assert steps[0]["with"]["ref"] == "${{ needs.test.outputs.sha }}"
    build, = [step["with"] for step in steps if "build-push-action" in step.get("uses", "")]
    assert build["context"] == "." and build["push"] is True
    assert build["platforms"] == "linux/amd64,linux/arm64"
    assert build["tags"] == "${{ steps.release.outputs.tags }}"


@pytest.mark.parametrize("ref,version,package,skip,expected", [
    ("v0.3.0-rc.1", "", "0.3.0rc1", False, "ish:0.3.0-rc.1"),
    ("main", "0.3.0-rc.1", "0.3.0rc1", False, "ish:0.3.0-rc.1"),
    ("v0.3.0", "", "0.3.0", False, "ish:0.3.0,ish:latest"),
    ("main", "0.3.0", "0.3.0", True, "ish:0.3.0"),
    ("refs/tags/v0.3.0-rc.1", "0.3.0", "0.3.0", False, None),
    ("v0.3.0", "", "0.3.0rc1", False, None),
    ("main", "latest", "0.3.0", False, None),
])
def test_release_tags(tmp_path, ref, version, package, skip, expected):
    steps = yaml.safe_load((WORKFLOWS / "release.yml").read_text())["jobs"]["release"]["steps"]
    policy = next(step for step in steps if step.get("id") == "release")
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{package}"\n')
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/convert_v011_history.py").write_text("converter")
    output = tmp_path / "output"
    env = dict(os.environ, IMAGE_NAME="ish", SOURCE_REF=ref, VERSION=version, SKIP_LATEST=str(skip).lower(),
               GITHUB_EVENT_NAME="workflow_dispatch" if version else "push", GITHUB_OUTPUT=str(output),
               GITHUB_SHA="a" * 40, TESTED_SHA="a" * 40, CHECKOUT_SHA="a" * 40)
    result = subprocess.run([sys.executable, "-c", policy["run"]], env=env, cwd=tmp_path)
    if expected is None:
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0
        assert f"tags={expected}" in output.read_text().splitlines()
