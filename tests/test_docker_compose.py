"""Verify the shipped Compose models without contacting a Docker daemon."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
DIGEST = "0123456789abcdef" * 4
IMAGE = f"frli4797/ish@sha256:{DIGEST}"


@pytest.fixture(scope="module")
def compose():
    """Find Docker Compose v2 or the standalone Compose binary."""
    for command in (["docker", "compose"], ["docker-compose"]):
        if shutil.which(command[0]) and subprocess.run(
            [*command, "version"], capture_output=True, check=False,
        ).returncode == 0:
            return command
    pytest.skip("Docker Compose is required to render the deployment examples")


def render(compose, tmp_path, example, digest=DIGEST):
    """Render a copy with synthetic operator settings and no inherited overrides."""
    target = tmp_path / "compose.yaml"
    shutil.copyfile(ROOT / example, target)
    (tmp_path / "api.env").write_text(
        "ISH_ACCOUNT_REGISTRY=/var/lib/ish/accounts/registry.sqlite\nISH_DRY_RUN=1\n"
    )
    env_file = tmp_path / "deploy.env"
    env_file.write_text(
        f"ISH_IMAGE_SHA256={digest}\nAPI_UID=1234\nAPI_GID=5678\n"
        "WORK_YAML=/operator/work/settings.yaml\n"
        "ISH_SIMULATION_SETTINGS=/staging/settings.yaml\n"
        "ISH_SIMULATION_DATA_DIR=/staging/state\n"
    )
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    return subprocess.run(
        [*compose, "--env-file", str(env_file), "--profile", "check", "-f", str(target),
         "config", "--format", "json"],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )


def test_simulation_services_share_digest_and_isolate_state(compose, tmp_path):
    rendered = render(compose, tmp_path, "compose.simulation.yaml")
    assert rendered.returncode == 0, rendered.stderr
    simulation, check = (
        json.loads(rendered.stdout)["services"][name] for name in ("simulation", "simulation-check")
    )
    assert simulation["command"] == ["python", "-m", "ish.app", "--dry-run", "--daemon"]
    assert check["command"] == ["python", "-m", "ish.app", "--dry-run"]
    assert check["profiles"] == ["check"]
    for service, volume in ((simulation, "simulation-data"), (check, "simulation-check-data")):
        assert service["image"] == IMAGE
        assert "build" not in service
        assert "ports" not in service
        assert service["environment"] == {
            "ISH_CONFIG_PATH": "/etc/ish-simulation", "ISH_METRICS_PORT": "",
        }
        settings, state = service["volumes"]
        assert (settings["source"], settings["target"]) == (
            "/staging/settings.yaml", "/etc/ish-simulation/settings.yaml",
        )
        assert settings["read_only"]
        assert settings["bind"]["create_host_path"] is False
        assert (state["type"], state["source"], state["target"]) == (
            "volume", volume, "/staging/state",
        )


def test_account_api_renders_explicit_gunicorn_command_and_isolated_mounts(compose, tmp_path):
    rendered = render(compose, tmp_path, "docs/compose.accounts.example.yaml")
    assert rendered.returncode == 0, rendered.stderr
    api = json.loads(rendered.stdout)["services"]["api"]
    assert api["image"] == IMAGE
    assert "build" not in api
    assert api.get("pull_policy") != "never"
    assert api["command"] == [
        "gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--timeout", "60",
        "--graceful-timeout", "45", "ish.account_api:create_app()",
    ]
    assert api["user"] == "1234:5678"
    assert api["environment"]["ISH_DRY_RUN"] == "1"
    port, = api["ports"]
    assert (port["host_ip"], str(port["published"]), port["target"]) == ("127.0.0.1", "8000", 8000)
    settings, registry, keys = api["volumes"]
    assert (settings["source"], settings["target"]) == (
        "/operator/work/settings.yaml", "/config/work/settings.yaml",
    )
    assert registry["target"] == "/var/lib/ish/accounts"
    assert keys["target"] == "/run/ish-keys"
    assert settings["read_only"] and keys["read_only"]
    assert not registry.get("read_only", False)
    assert all(mount["bind"]["create_host_path"] is False for mount in api["volumes"])


@pytest.mark.parametrize("example", ["compose.simulation.yaml", "docs/compose.accounts.example.yaml"])
def test_compose_requires_an_explicit_image_digest(compose, tmp_path, example):
    rendered = render(compose, tmp_path, example, digest="")
    assert rendered.returncode != 0
    assert "ISH_IMAGE_SHA256" in rendered.stderr
