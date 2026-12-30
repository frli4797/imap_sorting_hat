"""Verify the live worker protocol against synthetic indexed accounts and child failures."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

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
    with registry._connect() as db:
        db.execute("""INSERT INTO index_gaps(scope, folder, validity, uid)
                      SELECT scope, folder, validity, 41 FROM index_observations
                      WHERE uid=1 AND folder='INBOX' AND scope=(SELECT id FROM index_scopes WHERE owner='alice')""")
    gaps = child.run(registry, "alice", account)
    assert gaps["decisions"][0]["reason"] == "index_message_too_large"
    assert gaps["_source_evidence"][0] is None
    empty = child.run(registry, "alice", account, after=(1, 2 ** 63 - 1, -1))
    assert empty["decisions"] == empty["_source_evidence"] == []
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
    ("blocked", "deadline_exceeded"), ("startup", "deadline_exceeded"), ("deadline", "deadline_exceeded"),
    ("bad_proof", "preview_failed"), ("bad_uid", "preview_failed"), ("bad_destination", "preview_failed"),
    ("bad_generation", "preview_failed"), ("bad_publication", "preview_failed"), ("bad_text", "preview_failed"),
])
def test_failure_reaps_child_and_never_replays_current_request(
    indexed_review_fixture, worker, monkeypatch, behavior, error,
):
    """Drive the real socket through crashes, invalid frames and a blocked response."""
    child, _ = worker
    fixture = indexed_review_fixture
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    app = create_app(fixture.registry.path, secure_cookie=False)
    app.testing = True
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
    identity, review, cursor, deadline = _receive(channel, REQUEST_BYTES)
    if mode == "blocked":
        sleep(30)
    elif mode == "malformed":
        channel.sendall(b"\\0\\0\\0\\1?")
    elif mode == "oversized":
        channel.sendall((RESPONSE_BYTES + 1).to_bytes(4, "big"))
    elif mode == "late_identity":
        identity[0] = "previous-request"
        _send(channel, [identity, {"error": "configuration_changed"}], RESPONSE_BYTES, deadline)
    elif mode == "deadline":
        _send(channel, [identity, {"error": "deadline_exceeded"}], RESPONSE_BYTES, deadline)
    elif mode.startswith("bad_"):
        from ish.sorting_preview import preview_envelope

        envelope = preview_envelope([*identity[1:], review, cursor], deadline=deadline)
        result = envelope["result"]
        index = next(i for i, row in enumerate(result["decisions"]) if row["destination"] is not None)
        proposed = result["decisions"][index]
        match mode:
            case "bad_proof":
                result["_source_evidence"][index] = True
            case "bad_uid":
                proposed["uid"] = True
            case "bad_destination":
                result["_destination_generations"].pop(proposed["destination"])
            case "bad_generation":
                result["_filing_generations"][proposed["destination"]] = {}
            case "bad_publication":
                result["_model_publication"] = []
            case "bad_text":
                proposed["source_folder"] = chr(0xD800)
        _send(channel, [identity, envelope], RESPONSE_BYTES, deadline)
"""

    def start(command, **options):
        process = spawn([sys.executable, "-c", program, command[-1], behavior], **options)
        processes.append(process)
        return process

    with monkeypatch.context() as failure:
        failure.setattr(reusable_preview.subprocess, "Popen", start)
        if behavior in ("blocked", "startup"):
            failure.setattr(preview_runner, "DEADLINE_SECONDS", 0.5)
        with app.test_client() as client:
            response = client.post(
                f"/v1/accounts/{target[2]}/sorting-preview",
                headers={"Authorization": f"Bearer {fixture.tokens[0]}"}, json={},
                environ_overrides={"SERVER_SOFTWARE": "gunicorn/27.0.1"},
            )
        status, message = preview_runner.ERRORS[error]
        assert response.status_code == status and response.json == {"error": message, "code": error}

    with fixture.registry._connect(read_only=True) as db:
        assert db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone() == (0,)
    assert len(processes) == 1 and child._process is None
    assert child._lifecycle.done.wait(3) and processes[0].returncode is not None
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


def test_stalled_process_creation_does_not_extend_deadline_or_open_second_slot(
    indexed_review_fixture, worker, monkeypatch,
):
    """Time out while Popen is blocked and reap its late child before another launch."""
    child, requests = worker
    fixture = indexed_review_fixture
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    entered, release = Event(), Event()
    spawn = subprocess.Popen
    processes = []
    attempts = []

    def start(command, **options):
        attempts.append(command)
        if len(attempts) == 1:
            entered.set()
            assert release.wait(5)
        process = spawn(command, **options)
        processes.append(process)
        return process

    with monkeypatch.context() as budget:
        budget.setattr(reusable_preview.subprocess, "Popen", start)
        budget.setattr(preview_runner, "DEADLINE_SECONDS", 0.1)
        try:
            first = requests.submit(child.run, *target)
            assert entered.wait(3)
            with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                first.result(timeout=2)
            with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                child.run(*target)
            assert len(attempts) == 1 and not processes
            requests.submit(child.close).result(timeout=2)
            assert not release.is_set()
        finally:
            release.set()
        budget.setattr(preview_runner, "DEADLINE_SECONDS", 20)
        assert child.run(*target)["model_status"] == "ready"
        assert len(attempts) == len(processes) == 2 and child._process is processes[1]
        assert processes[0].returncode is not None


def test_process_ready_at_deadline_receives_no_request(indexed_review_fixture, worker, monkeypatch):
    """Leave a child that arrives at the exact deadline with its launcher for cleanup."""
    child, _ = worker
    fixture = indexed_review_fixture
    spawn = subprocess.Popen
    processes = []
    now = 4.0
    send = Mock()

    def start(command, **options):
        nonlocal now
        process = spawn(command, **options)
        processes.append(process)
        now = 4.125
        return process

    monkeypatch.setattr(reusable_preview.subprocess, "Popen", start)
    monkeypatch.setattr(reusable_preview, "monotonic", lambda: now)
    monkeypatch.setattr(reusable_preview, "_send", send)
    monkeypatch.setattr(preview_runner, "DEADLINE_SECONDS", 0.125)
    with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
        child.run(fixture.registry, "alice", fixture.accounts[0].id)
    assert child._lifecycle.done.wait(3)
    assert len(processes) == 1 and processes[0].returncode is not None
    assert child._process is None
    send.assert_not_called()


def test_launcher_thread_refusal_returns_error_and_leaves_slot_free(indexed_review_fixture, worker, monkeypatch):
    """Report a refused launcher as a safe API error and recover on a new request."""
    child, _ = worker
    fixture = indexed_review_fixture
    app = create_app(fixture.registry.path, secure_cookie=False)
    app.testing = True
    path = f"/v1/accounts/{fixture.accounts[0].id}/sorting-preview"
    options = dict(headers={"Authorization": f"Bearer {fixture.tokens[0]}"}, json={},
                   environ_overrides={"SERVER_SOFTWARE": "gunicorn/27.0.1"})
    refused = Mock(side_effect=RuntimeError("synthetic OS thread refusal"))

    with app.test_client() as client:
        with monkeypatch.context() as refusal:
            refusal.setattr(reusable_preview.Thread, "start", refused)
            response = client.post(path, **options)
        assert response.status_code == 502
        assert response.json == {"error": "The sorting preview could not be completed.", "code": "preview_failed"}
        refused.assert_called_once()
        assert child._lifecycle is None and child._process is None
        with fixture.registry._connect(read_only=True) as db:
            assert db.execute("SELECT COUNT(*) FROM sorting_previews").fetchone() == (0,)
        assert client.post(path, **options).status_code == 200
        assert child._process.poll() is None


@pytest.mark.parametrize("retirement", ["reply_timeout", "shutdown"])
def test_stalled_reap_does_not_extend_deadline_or_open_second_slot(
    indexed_review_fixture, worker, monkeypatch, retirement,
):
    """Bound caller waits and keep the slot until retirement completes."""
    child, requests = worker
    fixture = indexed_review_fixture
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    entered, release = Event(), Event()
    spawn = subprocess.Popen
    processes = []

    def start(command, **options):
        if not processes and retirement == "reply_timeout":
            command = [sys.executable, "-c", "from time import sleep; sleep(30)"]
        process = spawn(command, **options)
        if not processes:
            wait = process.wait

            def stalled_wait(*args, **kwargs):
                entered.set()
                assert release.wait(5)
                return wait(*args, **kwargs)

            process.wait = stalled_wait
        processes.append(process)
        return process

    with monkeypatch.context() as budget:
        budget.setattr(reusable_preview.subprocess, "Popen", start)
        if retirement == "shutdown":
            assert child.run(*target)["model_status"] == "ready"
        budget.setattr(preview_runner, "DEADLINE_SECONDS", 0.1)
        try:
            first = (requests.submit(child.close) if retirement == "shutdown"
                     else requests.submit(child.run, *target))
            assert entered.wait(3)
            if retirement == "shutdown":
                first.result(timeout=2)
            else:
                with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                    first.result(timeout=2)
            queued = [requests.submit(child.run, *target) for _ in range(2)]
            for job in queued:
                with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                    job.result(timeout=2)
            assert len(processes) == 1
            requests.submit(child.close).result(timeout=2)
            assert not release.is_set()
        finally:
            release.set()
        budget.setattr(preview_runner, "DEADLINE_SECONDS", 20)
        assert child.run(*target)["model_status"] == "ready"
    assert len(processes) == 2 and child._process is processes[1]
    assert processes[0].returncode is not None


@pytest.mark.parametrize("warm", [False, True])
def test_stalled_registry_lookup_keeps_slot_without_extending_deadline(indexed_review_fixture, worker, monkeypatch, warm):
    """Time out cold and warm file identity checks without overlapping another one."""
    child, requests = worker
    fixture = indexed_review_fixture
    path = fixture.registry.path
    entered, release, stall = Event(), Event(), Event()
    lookups = []

    class RegistryPath:
        """Block selected stat calls without touching the actual fixture registry."""

        def __str__(self):
            return str(path)

        def stat(self):
            if stall.is_set():
                lookups.append(True)
                entered.set()
                assert release.wait(5)
            return path.stat()

    target = (SimpleNamespace(path=RegistryPath()), "alice", fixture.accounts[0].id)
    if warm:
        assert child.run(*target)["model_status"] == "ready"
    previous = child._process
    stall.set()
    with monkeypatch.context() as budget:
        budget.setattr(preview_runner, "DEADLINE_SECONDS", 0.1)
        try:
            first = requests.submit(child.run, *target)
            assert entered.wait(3)
            with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                first.result(timeout=2)
            with pytest.raises(preview_runner.PreviewError, match="deadline_exceeded"):
                child.run(*target)
            assert len(lookups) == 1
        finally:
            release.set()
    assert child.run(*target)["model_status"] == "ready"
    if previous is not None:
        assert previous.returncode is not None and child._process is not previous


def test_replacing_registry_at_same_path_retires_worker(indexed_review_fixture, worker, tmp_path):
    """Replace the registry file in place and use a new child for the same owner and account."""
    child, _ = worker
    fixture = indexed_review_fixture
    path = fixture.registry.path
    target = (fixture.registry, "alice", fixture.accounts[0].id)
    original = child.run(*target)
    process = child._process
    replacement = Path(shutil.copy2(path, tmp_path / "replacement.sqlite"))
    assert replacement.stat().st_ino != path.stat().st_ino
    replacement.replace(path)
    assert child.run(*target) == original
    assert process.returncode is not None and child._process is not process
