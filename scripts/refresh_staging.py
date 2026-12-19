#!/usr/bin/env python3
"""Refresh the existing staging simulator from an approved image index."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen


REPO = "frli4797/imap_sorting_hat"
IMAGE = "frli4797/ish"
DIGEST = r"sha256:[a-f0-9]{64}"
INDEX_TYPES = ("application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json")
SERVICE = "simulation"
SETTINGS = "/etc/ish-simulation/settings.yaml"
SETTINGS_SOURCE = "/srv/appdata/ish-stage/settings.yaml"
DATA_VOLUME = "simulation-data"
STAGING_DATA_VOLUME = "ish-staging_simulation-data"
REVISION_LABEL = "org.opencontainers.image.revision"
COMMAND = ["python", "-m", "ish.app", "--dry-run", "--daemon"]


def capture(*command, **kwargs):
    """Run a Docker inspection command and return its standard output."""
    return subprocess.check_output(command, text=True, timeout=30, **kwargs).strip()


def get(url, headers=None):
    """Read public metadata using a bounded HTTPS request."""
    with urlopen(Request(url, headers=headers or {}), timeout=15) as response:
        return response.read()


def require_main_tip(candidate):
    """Refuse a stale tested revision before changing the staging service."""
    ref = json.loads(get(f"https://api.github.com/repos/{REPO}/git/ref/heads/main",
                         {"Cache-Control": "no-cache"}))
    if ref["object"]["sha"] != candidate:
        raise ValueError(f"Main has moved since {candidate} was tested.")


def gh_json(endpoint):
    """Read exact workflow metadata from GitHub with the controller credential."""
    return json.loads(capture("gh", "api", f"repos/{REPO}/{endpoint}"))


def read_publish_record(run):
    """Read the digest record emitted by the successful build job."""
    jobs = gh_json(f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs")["jobs"]
    by_name = {job["name"]: job for job in jobs}
    test, build = by_name.get("test", {}), by_name.get("build", {})
    if not (
        test.get("conclusion") == build.get("conclusion") == "success"
        and any(step["name"] == "Build and push (main)" and step["conclusion"] == "success"
                for step in build.get("steps", []))
    ):
        raise ValueError("The workflow attempt did not pass the test and publishing jobs.")

    name = f"published-image-{run['run_attempt']}"
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(["gh", "run", "download", str(run["id"]), "--repo", REPO,
                        "--name", name, "--dir", output], check=True, timeout=30)
        return json.loads((Path(output) / "published-image.json").read_text())


def resolve_digest(candidate):
    """Bind the image index to a successful push of the tested full main SHA."""
    if not re.fullmatch(r"[a-f0-9]{40}", candidate):
        raise ValueError("Provide the complete tested main commit SHA.")
    require_main_tip(candidate)
    runs = gh_json(f"actions/workflows/main.yaml/runs?event=push&branch=main&head_sha={candidate}")
    matches = [
        run for run in runs["workflow_runs"]
        if run["head_sha"] == candidate and run["event"] == "push" and run["head_branch"] == "main"
        and run["head_repository"]["full_name"] == REPO
    ]
    if len(matches) != 1 or matches[0]["conclusion"] != "success":
        raise ValueError("Expected one successful main push workflow for the tested commit.")
    run, = matches
    record = read_publish_record(run)
    if (
        record.get("sha") != candidate or record.get("attempt") != run["run_attempt"]
        or record.get("image") != IMAGE or not re.fullmatch(DIGEST, record.get("digest", ""))
    ):
        raise ValueError("The publish record does not match the successful main attempt.")
    return record["digest"]


def registry_index(digest):
    """Fetch the exact public image index by digest with a pull-only registry token."""
    token = json.loads(get(
        f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{IMAGE}:pull"
    ))["token"]
    return get(f"https://registry-1.docker.io/v2/{IMAGE}/manifests/{digest}", {
        "Authorization": f"Bearer {token}", "Accept": ", ".join(INDEX_TYPES),
    })


def verify_index(digest):
    """Require the registry bytes and platform descriptors to match the recorded index."""
    raw = registry_index(digest)
    if "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Registry index bytes do not match the published digest.")
    model = json.loads(raw)
    platforms = {
        entry.get("platform", {}).get("architecture") for entry in model.get("manifests", [])
        if entry.get("platform", {}).get("os") == "linux" and re.fullmatch(DIGEST, entry.get("digest", ""))
    }
    if model.get("mediaType") not in INDEX_TYPES or not {"amd64", "arm64"} <= platforms:
        raise ValueError("The recorded digest does not contain both Linux image platforms.")


def inspect(container):
    """Read the actual image, state and mounts from a Compose container."""
    if not container:
        raise ValueError("Expected an existing staging simulation container.")
    return json.loads(capture("docker", "inspect", container))[0]


def staging_mounts(model, image, candidate):
    """Validate the rendered service and describe its two expected mounts."""
    service = model["services"][SERVICE]
    if (
        service.get("image") != image or "build" in service
        or service.get("command") != COMMAND or service.get("entrypoint")
        or service.get("ports") or service.get("depends_on")
        or service.get("labels", {}).get(REVISION_LABEL) != candidate
        or service.get("environment", {}).get("ISH_CONFIG_PATH") != "/etc/ish-simulation"
        or service["environment"].get("ISH_METRICS_PORT") != ""
    ):
        raise ValueError("Staging must use the approved image and the isolated dry-run command.")

    mounts = service.get("volumes", [])
    settings = next((mount for mount in mounts if mount["target"] == SETTINGS), {})
    data = next((mount for mount in mounts if mount.get("type") == "volume"), {})
    if (
        len(mounts) != 2 or settings.get("type") != "bind"
        or settings.get("source") != SETTINGS_SOURCE
        or settings.get("read_only") is not True
        or settings.get("bind", {}).get("create_host_path") is not False
        or data.get("source") != DATA_VOLUME or data.get("read_only", False)
        or model.get("volumes", {}).get(DATA_VOLUME, {}).get("name") != STAGING_DATA_VOLUME
    ):
        raise ValueError("Staging requires a read-only settings bind and one writable data volume.")

    return {
        SETTINGS: ("bind", settings["source"], False),
        data["target"]: ("volume", STAGING_DATA_VOLUME, True),
    }


def check_mounts(container, expected):
    """Require the rendered service to retain the actual isolated staging mounts."""
    actual = {
        mount["Destination"]: (
            mount["Type"], mount.get("Name") or mount["Source"], mount["RW"],
        )
        for mount in container["Mounts"]
    }
    if actual != expected:
        raise ValueError("The simulation settings or data mount differs from the existing stack.")


def running_image(container, image, candidate):
    """Check that the container is running the approved reference with the dry-run command."""
    state = container["State"]
    return (
        container["Config"]["Image"] == image and container["Config"].get("Cmd") == COMMAND
        and container["Config"].get("Labels", {}).get(REVISION_LABEL) == candidate
        and state["Running"] and state.get("ExitCode", 0) == 0
        and state.get("Health", {}).get("Status") != "unhealthy"
    )


def refresh(stack, candidate, digest, compose_file):
    """Apply the controller-verified artifact and Compose model under the staging lock."""
    if not re.fullmatch(r"[a-f0-9]{40}", candidate) or not re.fullmatch(DIGEST, digest):
        raise ValueError("Invalid tested commit or published image digest.")
    if not (stack / ".env").is_file() or not compose_file:
        raise ValueError("Missing staging environment or verified Compose file.")
    image = f"{IMAGE}@{digest}"
    env = {**os.environ, "ISH_IMAGE_SHA256": digest.split(":")[1]}

    with (stack / ".refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_main_tip(candidate)
        verify_index(digest)
        project = ("docker", "compose", "--project-directory", str(stack),
                   "--env-file", str(stack / ".env"), "-p", "ish-staging")
        release = stack / f"refresh.{candidate}.{digest.split(':')[1]}"
        release.mkdir(mode=0o700, exist_ok=True)
        template = release / "compose.simulation.yaml"
        template.write_bytes(compose_file)
        revision = release / "compose.revision.json"
        revision.write_text(json.dumps({"services": {SERVICE: {"labels": {REVISION_LABEL: candidate}}}}))
        compose = (*project, "-f", str(template), "-f", str(revision))
        current = inspect(capture(*compose, "ps", "--all", "-q", SERVICE, env=env))
        expected = staging_mounts(
            json.loads(capture(*compose, "config", "--format", "json", env=env)), image, candidate,
        )
        check_mounts(current, expected)
        if running_image(current, image, candidate):
            print(f"Staging simulation already running {image}")
            return

        subprocess.run([*compose, "pull", SERVICE], check=True, env=env)
        image_id = capture("docker", "image", "inspect", "--format", "{{.Id}}", image)
        require_main_tip(candidate)
        subprocess.run([*compose, "up", "-d", "--no-build", "--pull", "never", "--no-deps", SERVICE],
                       check=True, env=env)
        running = inspect(capture(*compose, "ps", "--all", "-q", SERVICE, env=env))
        if not running_image(running, image, candidate) or running["Image"] != image_id:
            raise ValueError("Staging is not running the approved image.")
        check_mounts(running, expected)
        print(f"Staging simulation running {image} for {candidate}")


def promote(host, stack, candidate, expected_digest=None):
    """Verify the published digest on the controller and invoke the remote staging check."""
    digest = resolve_digest(candidate)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("The tested build does not match the explicitly approved digest.")
    compose_file = capture("git", "show", f"{candidate}:compose.simulation.yaml")
    remote = shlex.join([
        "python3", "-c", Path(__file__).read_text(), "--remote-apply", stack, candidate, digest,
    ])
    subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "--", host, remote],
                   input=compose_file, text=True, check=True)


def main():
    """Run on the staging controller with the scheduler's tested main SHA."""
    if sys.argv[1:2] == ["--remote-apply"]:
        _, _, stack, candidate, digest = sys.argv
        refresh(Path(stack).expanduser().resolve(), candidate, digest, sys.stdin.buffer.read())
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", help="Full main SHA approved by staging QA")
    parser.add_argument("--host", required=True, help="SSH destination for the staging host")
    parser.add_argument("--stack", default="~/ish-staging", help="Existing Compose directory on staging")
    parser.add_argument("--expected-digest", help="Optional promotion cross-check, including sha256:")
    args = parser.parse_args()
    promote(args.host, args.stack, args.candidate, args.expected_digest)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Staging refresh deferred: {error}") from None
