"""Verify the staging promotion with stubbed GitHub, registry and Docker calls."""

import hashlib
import json
from pathlib import Path
import runpy
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "refresh_staging.py"
SHA = "a" * 40
OTHER_SHA = "b" * 40
PLATFORMS = [dict(os="linux", architecture=arch) for arch in ("amd64", "arm64")]


def index(platforms=PLATFORMS):
    """Return a synthetic multi-platform index and its digest."""
    data = json.dumps({
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {"platform": platform, "digest": "sha256:" + str(number) * 64,
             "mediaType": "application/vnd.oci.image.manifest.v1+json"}
            for number, platform in enumerate(platforms, 1)
        ],
    }).encode()
    return data, "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def script():
    """Load the operator script without invoking either deployment entry point."""
    return runpy.run_path(str(SCRIPT))["refresh"].__globals__


@pytest.fixture
def evidence(script, monkeypatch):
    """Provide one successful main push run and its published index record."""
    record = {"sha": SHA, "image": "frli4797/ish", "digest": index()[1], "attempt": 1}
    run = dict(id=42, head_sha=SHA, event="push", head_branch="main", conclusion="success",
               run_attempt=1, head_repository={"full_name": "frli4797/imap_sorting_hat"})
    monkeypatch.setitem(script, "require_main_tip", lambda candidate: None)
    monkeypatch.setitem(script, "gh_json", lambda endpoint: {"workflow_runs": [run]})
    monkeypatch.setitem(script, "read_publish_record", lambda result: record)
    return run, record


def test_resolves_digest_from_exact_successful_main_build(script, evidence):
    assert script["resolve_digest"](SHA) == index()[1]


@pytest.mark.parametrize("event", ["pull_request", "workflow_dispatch"])
def test_refuses_runs_that_did_not_publish_from_main(script, evidence, event):
    run, _ = evidence
    run["event"] = event
    with pytest.raises(ValueError, match="successful main push"):
        script["resolve_digest"](SHA)


@pytest.mark.parametrize("change", ["missing", "stale SHA", "stale attempt"])
def test_refuses_missing_or_stale_publish_evidence(script, evidence, change):
    _, record = evidence
    if change == "missing":
        record.pop("digest")
    elif change == "stale SHA":
        record["sha"] = OTHER_SHA
    else:
        record["attempt"] = 2
    with pytest.raises(ValueError, match="publish record"):
        script["resolve_digest"](SHA)


def test_refuses_a_different_approved_digest_before_ssh(script, monkeypatch):
    monkeypatch.setitem(script, "resolve_digest", lambda candidate: index()[1])
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("SSH called"))
    with pytest.raises(ValueError, match="approved digest"):
        script["promote"]("example.invalid", "ish-staging", SHA, "sha256:" + "d" * 64)


def test_refuses_skipped_publish_step_even_if_run_succeeded(script, monkeypatch):
    jobs = [
        {"name": "test", "conclusion": "success"},
        {"name": "build", "conclusion": "success", "steps": [
            {"name": "Build and push (main)", "conclusion": "skipped"},
        ]},
    ]
    monkeypatch.setitem(script, "gh_json", lambda endpoint: {"jobs": jobs})
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("Downloaded artifact"))
    with pytest.raises(ValueError, match="publishing jobs"):
        script["read_publish_record"]({"id": 42, "run_attempt": 1})


@pytest.fixture
def staging(script, tmp_path, monkeypatch):
    """Provide matching rendered and current staging mounts and collect Docker calls."""
    (tmp_path / ".env").touch()
    digest = index()[1]
    labels = {"org.opencontainers.image.revision": SHA}
    model = {
        "services": {"simulation": {
            "image": f"frli4797/ish@{digest}",
            "command": ["python", "-m", "ish.app", "--dry-run", "--daemon"],
            "labels": labels,
            "environment": {"ISH_CONFIG_PATH": "/etc/ish-simulation", "ISH_METRICS_PORT": ""},
            "volumes": [
                {"type": "bind", "source": "/srv/appdata/ish-stage/settings.yaml", "read_only": True,
                 "target": "/etc/ish-simulation/settings.yaml", "bind": {"create_host_path": False}},
                {"type": "volume", "source": "simulation-data", "target": "/var/lib/ish"},
            ],
        }},
        "volumes": {"simulation-data": {"name": "ish-staging_simulation-data"}},
    }
    mounts = [
        {"Type": "bind", "Source": "/srv/appdata/ish-stage/settings.yaml", "RW": False,
         "Destination": "/etc/ish-simulation/settings.yaml"},
        {"Type": "volume", "Name": "ish-staging_simulation-data", "RW": True,
         "Destination": "/var/lib/ish"},
    ]
    running = {
        "Config": {"Image": model["services"]["simulation"]["image"], "Cmd": script["COMMAND"], "Labels": labels},
        "Image": "sha256:platform-image-id", "State": {"Running": True}, "Mounts": mounts,
    }
    current = {
        **running, "Config": {**running["Config"], "Image": "frli4797/ish@sha256:" + "e" * 64},
    }
    calls = []

    def capture(*command, **kwargs):
        if command[:2] == ("docker", "inspect"):
            return json.dumps([running if ("up",) in calls else current])
        if command[:3] == ("docker", "image", "inspect"):
            return running["Image"]
        if command[-3:] == ("config", "--format", "json"):
            assert kwargs["env"]["ISH_IMAGE_SHA256"] == digest.split(":")[1]
            assert json.loads(Path(command[-4]).read_text())["services"]["simulation"]["labels"] == labels
            return json.dumps(model)
        if command[-4:] == ("ps", "--all", "-q", "simulation"):
            return "container"
        pytest.fail(f"Unexpected inspection command: {command}")

    def run(command, *, check, env):
        assert check is True
        assert env["ISH_IMAGE_SHA256"] == digest.split(":")[1]
        if command[-2:] == ["pull", "simulation"]:
            calls.append(("pull",))
        else:
            assert command[-7:] == ["up", "-d", "--no-build", "--pull", "never", "--no-deps", "simulation"]
            calls.append(("up",))

    monkeypatch.setitem(script, "capture", capture)
    monkeypatch.setitem(script, "require_main_tip", lambda candidate: None)
    monkeypatch.setitem(script, "registry_index", lambda digest: index()[0])
    monkeypatch.setattr(subprocess, "run", run)
    return tmp_path, model, current, running, calls


def test_verified_index_pulls_and_restarts_only_simulation(script, staging):
    stack, _, _, _, calls = staging
    script["refresh"](stack, SHA, index()[1], b"test compose")
    assert calls == [("pull",), ("up",)]


def test_verified_running_digest_is_deduplicated(script, staging):
    stack, _, current, running, calls = staging
    current.update(running)
    script["refresh"](stack, SHA, index()[1], b"test compose")
    assert calls == []


@pytest.mark.parametrize("change", ["stale registry digest", "one platform", "unsafe command", "unsafe volume"])
def test_refuses_before_restarting(script, staging, monkeypatch, change):
    stack, model, _, _, calls = staging
    digest = index()[1]
    if change == "stale registry digest":
        monkeypatch.setitem(script, "registry_index", lambda digest: b"another index")
    elif change == "one platform":
        contents, digest = index(PLATFORMS[:1])
        monkeypatch.setitem(script, "registry_index", lambda digest: contents)
    elif change == "unsafe command":
        model["services"]["simulation"]["command"].remove("--dry-run")
    else:
        model["volumes"]["simulation-data"]["name"] = "production"
    with pytest.raises(ValueError):
        script["refresh"](stack, SHA, digest, b"test compose")
    assert calls == []


def test_failed_pull_prevents_recreation(script, staging, monkeypatch):
    def fail_pull(command, **kwargs):
        assert command[-2:] == ["pull", "simulation"]
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail_pull)
    with pytest.raises(subprocess.CalledProcessError):
        script["refresh"](staging[0], SHA, index()[1], b"test compose")


def test_main_tip_is_rechecked_after_pull(script, staging, monkeypatch):
    stack, _, _, _, calls = staging

    def recheck(candidate):
        if calls:
            raise ValueError("main has moved")

    monkeypatch.setitem(script, "require_main_tip", recheck)
    with pytest.raises(ValueError, match="main has moved"):
        script["refresh"](stack, SHA, index()[1], b"test compose")
    assert calls == [("pull",)]
