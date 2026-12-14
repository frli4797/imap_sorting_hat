"""Exercise the standalone upgrade in a private directory with Docker replaced."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import yaml


EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "sorter-upgrade"
DOCKER = r"""#!/usr/bin/env bash
set -eu
echo "$*" >> "$TRACE"
case "$*" in
    *'{{.Id}}'*) printf '%064d\n' 1 ;;
    *'com.docker.compose.project'*) echo "$MANAGER" ;;
    *'ISH_CONFIG_PATH='*) echo yes ;;
    *'.Mounts'*) echo "$OLD" ;;
    *'.State.ExitCode'*) echo exited:0 ;;
    *'.State.Status'*) echo "$STATUS" ;;
    *'config --images') echo fixture ;;
    'run --rm -i --network none '*)
        exec "$PYTHON" check-settings.py config/settings.yaml ;;
    'compose '*|'stop '*|'update '*) exit 0 ;;
    *) exit 99 ;;
esac
"""


@pytest.fixture
def upgrade(tmp_path):
    """Use synthetic mail data and run only the offline checker inside fake Docker."""
    work = shutil.copytree(EXAMPLE, tmp_path / "upgrade")
    old = tmp_path / "old mount"
    (old / "data").mkdir(parents=True)
    (old / "data" / "cache.sqlite").write_bytes(b"old cache")
    settings = dict(host="imap.example.org", username="sorter", password="old-secret",
                    openai_api_key="old-key", source_folders=["INBOX"],
                    destination_folders=[f"Archive/{i}" for i in range(9)])
    (old / "settings.yaml").write_text(yaml.safe_dump(settings))
    docker = tmp_path / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o700)
    trace = tmp_path / "trace"

    def run(script, *args, **env):
        """Keep the CLI stand-in first on PATH and check for secret diagnostics."""
        result = subprocess.run(
            ["bash", str(work / script), *args], cwd=tmp_path, capture_output=True, text=True,
            env=dict(PATH=f"{tmp_path}:/bin:/usr/bin", PYTHON=sys.executable, TRACE=str(trace),
                     OLD=str(old), MANAGER="standalone", STATUS="exited") | env,
        )
        output = result.stdout + result.stderr + trace.read_text()
        for value in ("old-secret", "old-key", "new-secret", "new-key"):
            assert value not in output
        return result

    return work, old, trace, run


def test_backup_and_nine_folder_trial(upgrade):
    work, old, trace, run = upgrade
    result = run("prepare-sorter.sh", "ish-live")
    assert result.returncode == 0, result.stderr
    target = work / "config" / "settings.yaml"
    assert target.stat().st_mode & 0o777 == 0o600
    assert not (work / "config" / "data").exists()
    with tarfile.open(work / "before.tar") as archive:
        assert archive.extractfile("./data/cache.sqlite").read() == b"old cache"
        assert archive.extractfile("./settings.yaml").read() == target.read_bytes()
    settings = yaml.safe_load(target.read_text())
    assert len(settings["destination_folders"]) == 9
    settings.update(password="new-secret", openai_api_key="new-key")
    target.write_text(yaml.safe_dump(settings))
    result = run("trial-sorter.sh")
    assert result.returncode == 0, result.stderr
    assert yaml.safe_load((old / "settings.yaml").read_text())["password"] == "old-secret"
    assert [line for line in trace.read_text().splitlines() if " up " in line] == [
        "compose -f compose.yaml up --exit-code-from sorter sorter"
    ]
    sorter = yaml.safe_load((work / "compose.yaml").read_text())["services"]["sorter"]
    assert "--dry-run" in sorter["command"] and "--daemon" not in sorter["command"]
    assert sorter["restart"] == "no"


@pytest.mark.parametrize("case", ["password", "openai_api_key", "folders", "invalid", "running"])
def test_failed_checks_never_start_trial(upgrade, case):
    work, _, trace, run = upgrade
    assert run("prepare-sorter.sh", "ish-live").returncode == 0
    target = work / "config" / "settings.yaml"
    settings = yaml.safe_load(target.read_text())
    if case != "password":
        settings["password"] = "new-secret"
    if case != "openai_api_key":
        settings["openai_api_key"] = "new-key"
    if case == "folders":
        settings["destination_folders"].pop()
    target.write_text("password: [new-secret" if case == "invalid" else yaml.safe_dump(settings))
    result = run("trial-sorter.sh", STATUS="running" if case == "running" else "exited")
    assert result.returncode != 0
    assert " up " not in trace.read_text()


def test_compose_project_rejected_before_stop(upgrade):
    _, _, trace, run = upgrade
    assert run("prepare-sorter.sh", "ish-live", MANAGER="compose").returncode != 0
    assert "stop -t" not in trace.read_text()


def test_failed_archive_blocks_trial(upgrade):
    work, _, trace, run = upgrade
    tar = work.parent / "tar"
    tar.write_text("#!/bin/sh\nexit 1\n")
    tar.chmod(0o700)
    assert run("prepare-sorter.sh", "ish-live").returncode != 0
    assert "stop -t" in trace.read_text()
    assert not (work / "config").exists()
    assert not (work / "old-container").exists()
    assert run("trial-sorter.sh").returncode != 0
    assert " up " not in trace.read_text()
