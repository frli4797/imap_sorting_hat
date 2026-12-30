"""Verify the live worker protocol against synthetic indexed accounts and child failures."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ish import preview_runner, reusable_preview
from ish.account_api import create_app
from ish.account_registry import AccountRegistry
from registry_fixtures import settings

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Gunicorn worker transport is POSIX")


@pytest.fixture
def worker(monkeypatch):
    """Own and clean up children created by this test, keeping the real entrypoint."""
    source = str(Path(__file__).resolve().parents[1] / "src")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH")))))
    worker = reusable_preview.PreviewWorker()
    monkeypatch.setattr(reusable_preview, "worker", worker)
    with ThreadPoolExecutor(max_workers=2) as requests:
        yield worker, requests
    worker.close()


def test_gunicorn_reuses_worker_and_isolates_overlapping_uids(indexed_review_fixture, worker):
    """Exercise the route selector, current authorization and account-bound process lifetime."""
    child, _ = worker
    fixture = indexed_review_fixture
    app = create_app(fixture.registry.path, secure_cookie=False)

    def preview(client, index, *, owner=None, gunicorn=True):
        return client.post(
            f"/v1/accounts/{fixture.accounts[index].id}/sorting-preview",
            headers={"Authorization": f"Bearer {fixture.tokens[index if owner is None else owner]}"},
            query_string={"include_review": "true"}, json={},
            environ_overrides={"SERVER_SOFTWARE": "gunicorn/27.0.1"} if gunicorn else {},
        )

    with app.test_client() as client:
        assert child._process is None
        baseline = preview(client, 0, gunicorn=False)
        assert baseline.status_code == 200 and child._process is None
        response = preview(client, 0)
        first = child._process
        assert response.status_code == 200 and first.poll() is None
        assert preview(client, 0).status_code == 200 and child._process is first
        assert preview(client, 1, owner=0).status_code == 404 and child._process is first
        bob = preview(client, 1)
        assert bob.status_code == 200 and child._process is not first
        assert first.returncode is not None
        decisions = [next(row for row in result.json["decisions"] if row["uid"] == 1)
                     for result in (baseline, response, bob)]
        identity = ("source_folder", "uid", "uidvalidity", "destination", "confidence", "review")
        assert [decisions[0][key] for key in identity] == [decisions[1][key] for key in identity]
        assert [row["uidvalidity"] for row in decisions] == [31, 31, 82]
        assert [row["destination"] for row in decisions] == ["INBOX/Work/A", "INBOX/Work/A", "INBOX/Work/B"]

    process = child._process
    child.close()
    assert process.returncode is not None and child._process is None
    fixture.imap_factory.assert_not_called()
    fixture.embeddings.assert_not_called()


def test_warm_worker_revalidates_registry_model_and_vectors(indexed_review_fixture, worker, tmp_path, monkeypatch):
    """Share imports while loading fresh settings, vectors and model state for every request."""
    child, requests = worker
    fixture = indexed_review_fixture
    registry, account = fixture.registry, fixture.accounts[0].id
    baseline = preview_runner.run_preview(registry, "alice", account, include_review=True)
    jobs = [requests.submit(child.run, registry, "alice", account, include_review=review)
            for review in (True, False)]
    with_review, without_review = [job.result() for job in jobs]
    assert with_review == baseline
    assert all("review" not in row for row in without_review["decisions"])
    process = child._process
    with monkeypatch.context() as environment:
        environment.setenv("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD", "1")
        stricter = child.run(registry, "alice", account)
        assert stricter["counts"]["proposed"] == 0
        assert stricter["_configuration_revision"] != baseline["_configuration_revision"]
        assert process.returncode is not None
    assert child.run(registry, "alice", account)["counts"] == baseline["counts"]
    process = child._process

    settings(fixture, 0, dry_run=True)
    updated = child.run(registry, "alice", account)
    assert updated["manual_effective_dry_run"] is True
    assert updated["_configuration_revision"] != baseline["_configuration_revision"]
    assert updated["counts"] == baseline["counts"] and child._process is process

    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors")
    current = child.run(registry, "alice", account)
    assert current["model_status"] == "ready" and current["counts"]["proposed"] == 0
    assert current["decisions"][-1]["reason"] == "vector_unavailable"

    with registry._connect() as db:
        db.execute("DELETE FROM account_training_models")
    assert child.run(registry, "alice", account)["model_status"] == "model_missing"
    assert child._process is process

    sibling = AccountRegistry(shutil.copy2(registry.path, tmp_path / "sibling.sqlite"))
    assert child.run(sibling, "alice", account)["model_status"] == "model_missing"
    assert process.returncode is not None
    process = child._process
    with pytest.raises(preview_runner.PreviewError, match="account_not_found"):
        child.run(registry, "alice", fixture.accounts[1].id)
    assert process.returncode is not None


@pytest.mark.parametrize(("behavior", "error"), [
    ("crash", "preview_failed"), ("malformed", "preview_failed"),
    ("oversized", "preview_failed"), ("late_identity", "preview_failed"),
    ("blocked", "deadline_exceeded"), ("startup", "deadline_exceeded"),
])
def test_failure_reaps_child_and_never_replays_current_request(
    indexed_review_fixture, worker, monkeypatch, behavior, error,
):
    """Drive the real socket through crashes, invalid frames and a blocked response."""
    child, _ = worker
    fixture = indexed_review_fixture
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    spawn = subprocess.Popen
    processes = []
    program = """
import socket
import sys
from time import sleep
from ish.reusable_preview import _receive, _send, REQUEST_BYTES, RESPONSE_BYTES

with socket.socket(fileno=int(sys.argv[1])) as channel:
    mode = sys.argv[2]
    if mode == "startup":
        sleep(30)
    identity, _, _, deadline = _receive(channel, REQUEST_BYTES)
    if mode == "blocked":
        sleep(30)
    elif mode == "malformed":
        channel.sendall(b"\\0\\0\\0\\1?")
    elif mode == "oversized":
        channel.sendall((RESPONSE_BYTES + 1).to_bytes(4, "big"))
    elif mode == "late_identity":
        identity[0] = "previous-request"
        _send(channel, [identity, {"error": "configuration_changed"}], RESPONSE_BYTES, deadline)
"""

    def start(command, **options):
        process = spawn([sys.executable, "-c", program, command[-1], behavior], **options)
        processes.append(process)
        return process

    with monkeypatch.context() as failure:
        failure.setattr(reusable_preview.subprocess, "Popen", start)
        if behavior in ("blocked", "startup"):
            failure.setattr(preview_runner, "DEADLINE_SECONDS", 0.5)
        with pytest.raises(preview_runner.PreviewError, match=error):
            child.run(*target)

    assert len(processes) == 1 and processes[0].returncode is not None
    assert child._process is None
    assert child.run(*target)["model_status"] == "ready"


def test_queue_timeout_keeps_current_worker_slot(indexed_review_fixture, worker, monkeypatch):
    """A queued caller times out independently without disrupting the active slot."""
    child, requests = worker
    fixture = indexed_review_fixture
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    child.run(*target)
    process = child._process
    monkeypatch.setattr(preview_runner, "DEADLINE_SECONDS", 0.02)

    with child._lock:
        job = requests.submit(child.run, *target)
        with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
            job.result(timeout=3)
    assert child._process is process and process.poll() is None
