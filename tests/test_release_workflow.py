"""Exercise the release workflow's actual tag policy without Docker or credentials."""

import base64
from io import BytesIO
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_release_builds_only_the_tested_revision_once():
    """Only trusted release logic runs in the final writer, after tested-image publication."""
    workflow = yaml.safe_load((WORKFLOWS / "release.yml").read_text())
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"] == "release-publication"
    assert not workflow[True]["workflow_dispatch"]["inputs"]["create_tag"]["default"]
    assert [job for job, spec in jobs.items() if "permissions" in spec] == ["publish"]
    writer = jobs["publish"]
    assert writer["permissions"] == {"contents": "write"} and writer["needs"] == ["test", "release"]
    assert writer["if"] == "needs.release.outputs.push == 'true'"
    checkout, create = writer["steps"]
    assert checkout["with"]["ref"] == "${{ github.sha }}" and not checkout["with"]["persist-credentials"]
    assert create["run"] == "python3 -I workflow/.github/release.py publish"
    assert "secrets." not in str(writer) and "inputs.ref" not in str(writer) and "build-push-action" not in str(writer)
    assert jobs["test"]["uses"] == "./.github/workflows/main.yaml"
    assert jobs["test"]["with"]["tests_only"] is True
    assert jobs["release"]["needs"] == "test"
    steps = jobs["release"]["steps"]
    assert steps[0]["with"]["ref"] == "${{ needs.test.outputs.sha }}"
    build, = [step["with"] for step in steps if "build-push-action" in step.get("uses", "")]
    check = next(i for i, step in enumerate(steps) if step.get("id") == "check")
    assert steps[check]["run"].endswith("release.py check")
    assert all(step["if"] == "steps.check.outputs.push == 'true'" for step in steps[check + 1:])
    assert build["context"] == steps[0]["with"]["path"] == "source" and build["push"] is True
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
    ("other-workflow", "0.3.0", "0.3.0", False, None),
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
               GITHUB_REF="refs/heads/other" if ref == "other-workflow" else "refs/heads/main",
               GITHUB_SHA="a" * 40, TESTED_SHA="a" * 40, CHECKOUT_SHA="a" * 40)
    result = subprocess.run([sys.executable, "-c", policy["run"]], env=env, cwd=tmp_path)
    if expected is None:
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0
        assert f"tags={expected}" in output.read_text().splitlines()


SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64
TAG = "v0.3.0-rc.6"
NOTES = (f"# Release notes for {TAG}\n\n[Guide](accounts.md) [Here](#registry-upgrade-and-rollback) "
         "[PR](https://github.com/frli4797/imap_sorting_hat/pull/100)")


@pytest.fixture
def publication(tmp_path, monkeypatch):
    """Run the actual helper against synthetic GitHub and registry responses."""
    values = dict(GITHUB_REPOSITORY="owner/ish", GITHUB_SERVER_URL="https://github.com", GITHUB_RUN_ID="42",
                  GITHUB_EVENT_NAME="push", VERSION=TAG[1:], SKIP_LATEST="false", TESTED_SHA=SHA,
                  GITHUB_OUTPUT=str(tmp_path / "output"), IMAGE_NAME="owner/ish", CREATE_TAG="false",
                  MISSING="false", DIGEST=DIGEST, CONVERTER="d" * 64)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    state = dict(notes=NOTES, refs=[dict(ref=f"refs/tags/{TAG}", object=dict(type="tag", sha="e" * 40))],
                 releases=[], writes=[], digest=DIGEST, commit=SHA, image=False)

    def registry(request, timeout):
        """Permit only public token and manifest lookup GETs, including checked repository identity."""
        if isinstance(request, str):
            assert request == "https://auth.docker.io/token?service=registry.docker.io&scope=repository:owner/ish:pull"
            return BytesIO(b'{"token": "read-only"}')
        assert request.get_method() == "GET" and request.headers["Authorization"] == "Bearer read-only"
        path = request.full_url.removeprefix("https://registry-1.docker.io/v2/owner/ish/")
        if path == "tags/list?n=1":
            response = BytesIO(json.dumps(dict(name=state.get("repo", "owner/ish"), tags=["edge"])).encode())
        else:
            assert path == "manifests/" + os.environ["VERSION"]
            if state.get("offline"):
                raise TimeoutError
            if not state["image"]:
                error = dict(errors=[dict(code=state.get("error", "MANIFEST_UNKNOWN"))])
                raise HTTPError(path, state.get("status", 404), "", {}, BytesIO(json.dumps(error).encode()))
            response = BytesIO()
            response.headers = {"Docker-Content-Digest": state["digest"]}
        response.status = 200
        return response

    def invoke(command, **kwargs):
        """Check exact commands and apply create-only operations to the synthetic state."""
        assert command[:2] == ["gh", "api"]
        path = command[2].removeprefix("repos/owner/ish/")
        if path == f"contents/docs/release-notes.md?ref={SHA}":
            response = dict(content=base64.b64encode(state["notes"].encode()).decode())
        elif path == "git/matching-refs/tags/v" + os.environ["VERSION"]:
            response = state["refs"]
        elif path == "git/tags/" + "e" * 40:
            response = dict(object=dict(type="commit", sha=state["commit"]))
        elif path.startswith("releases?per_page=100&page="):
            start = (int(path.split("=")[-1]) - 1) * 100
            response = state["releases"][start:start + 100]
        else:
            assert command[3:] == ["--method", "POST", "--input", "-"]
            data = json.loads(kwargs["input"])
            state["writes"].append(path)
            if path == "git/refs":
                assert data == dict(ref="refs/tags/v" + os.environ["VERSION"], sha=SHA)
                response = dict(ref=data["ref"], object=dict(type="commit", sha=SHA))
                state["refs"].append(response)
            else:
                assert path == "releases" and data["target_commitish"] == SHA
                response = dict(data, draft=False)
                state["releases"].append(response)
                if state.pop("lost_response", False):
                    return subprocess.CompletedProcess(command, 1)
        return subprocess.CompletedProcess(command, 0, json.dumps(response).encode())

    monkeypatch.setattr("urllib.request.urlopen", registry)
    monkeypatch.setattr(subprocess, "run", invoke)
    return runpy.run_path(str(WORKFLOWS.parent / "release.py"))["run"], state, tmp_path / "output"


def test_release_candidate_recovery(publication):
    """A lost publication reply must leave a human-edited release intact, even beyond page one."""
    run, state, output = publication
    state.update(lost_response=True, releases=[dict(tag_name="other")] * 100)
    run("check")
    assert output.read_text() == "push=true\nmissing=false\n"
    state["image"] = True
    with pytest.raises(SystemExit, match="GitHub request failed"):
        run("publish")
    release = state["releases"][-1]
    assert release["prerelease"] and release["make_latest"] == "false"
    link = f"https://github.com/owner/ish/blob/{TAG}/docs/"
    for fragment in (link + "accounts.md", link + "release-notes.md#registry-upgrade-and-rollback",
                     "https://github.com/frli4797/imap_sorting_hat/pull/100", SHA, "/actions/runs/42", DIGEST, "d" * 64):
        assert fragment in release["body"]
    release["body"] = "human edit"
    run("publish")
    run("check")
    assert release["body"] == "human edit" and state["writes"] == ["releases"]
    assert "push=false" in output.read_text()


@pytest.mark.parametrize("skip", ["true", "false"])
def test_missing_manual_tag(publication, monkeypatch, skip):
    """Require explicit manual consent and verify both stable latest policies."""
    run, state, output = publication
    state.update(refs=[], notes=NOTES.replace(TAG, "v1.0.0"))
    monkeypatch.setenv("VERSION", "1.0.0")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("SKIP_LATEST", skip)
    with pytest.raises(SystemExit, match="Missing release tag"):
        run("check")
    monkeypatch.setenv("CREATE_TAG", "true")
    run("check")
    assert "missing=true" in output.read_text()
    state["image"] = True
    with pytest.raises(SystemExit, match="disappeared"):
        run("publish")
    monkeypatch.setenv("MISSING", "true")
    run("publish")
    release, = state["releases"]
    assert not release["prerelease"] and release["make_latest"] == str(skip == "false").lower()
    assert state["writes"] == ["git/refs", "releases"]


@pytest.mark.parametrize("change", [
    dict(notes="wrong notes"), dict(refs=[]), dict(commit="f" * 40), dict(refs={}),
    dict(releases=[dict(tag_name=TAG, draft=True)]),
    dict(releases=[dict(tag_name=TAG, draft=False, prerelease=False)]),
    dict(digest="sha256:" + "0" * 64), dict(status=401), dict(status=429),
    dict(error="NAME_UNKNOWN"), dict(repo="other"), dict(offline=True),
])
def test_release_conflicts(publication, change):
    """Stop before publishing on ambiguous remote state or mismatched inputs."""
    run, state, output = publication
    state.update(change)
    if "digest" not in change:
        with pytest.raises(SystemExit):
            run("check")
        assert not output.exists()
    state["image"] = not set(change).intersection({"error", "status", "repo"})
    with pytest.raises(SystemExit):
        run("publish")
    assert state["writes"] == []


def test_release_post_serializes_stdin(tmp_path, monkeypatch):
    """Pass a release body through an actual process boundary with no network or credentials."""
    cli = tmp_path / "gh"
    cli.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(json.load(sys.stdin)))\n")
    cli.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/ish")
    api = runpy.run_path(str(WORKFLOWS.parent / "release.py"))["api"]
    payload = {"name": "v1.0.0", "body": "Release notes\n\n⚠"}
    assert api("releases", payload) == payload


def test_release_full_retry_never_repushes(publication, monkeypatch):
    """A fresh dispatch and a full retry must both stop after an orphaned push."""
    run, state, output = publication
    run("check")
    assert "push=true" in output.read_text()
    output.unlink()
    state["image"] = True
    for event in ("push", "workflow_dispatch"):
        monkeypatch.setenv("GITHUB_EVENT_NAME", event)
        with pytest.raises(SystemExit, match="publish"):
            run("check")
        assert not output.exists() and not state["writes"]
    run("publish")
    assert not output.exists() and state["writes"] == ["releases"]
    state["image"] = False
    with pytest.raises(SystemExit, match="missing"):
        run("check")
    assert not output.exists() and state["writes"] == ["releases"]
