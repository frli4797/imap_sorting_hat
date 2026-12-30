"""Registry monitoring must preserve private recovery and operational state."""

import io
import json
import sys
from unittest.mock import Mock

from prometheus_client import generate_latest

from registry_fixtures import (  # noqa: F401
    automatic_fixture, import_fixture, move_fixture, prepare_model, registry_fixture, settings,
)
from ish import registry_monitoring

from ish.registry_monitoring import Monitor, public_pass, registry_snapshot


def test_public_pass_rebuilds_an_allowlisted_result():
    raw = {
        "status": "complete", "mode": "live", "examined": 4,
        "decisions": {"low_confidence": 2, "private-folder": 1},
        "outcomes": [{"status": "applied", "reason": "private-mail"},
                     {"status": "outcome_unknown", "reason": "private-key"}],
        "operation_id": "private-operation", "model_publication": "private-model",
    }
    result = public_pass("automatic", raw, 1)
    assert result["counts"]["examined"] == 4
    assert result["decisions"] == {"low_confidence": 2, "other": 1}
    assert result["moves"] == {"applied": 1, "outcome_unknown": 1}
    assert "private" not in json.dumps(result)
    issues = public_pass("index", {"status": "partial", "issues": ["index_message_too_large", "private"]}, 1)
    assert issues["issues"] == ["index_message_too_large", "other"]


def test_lost_result_has_no_fabricated_work_and_idle_logs_are_bounded(monkeypatch, capsys):
    monitor = Monitor("index")
    monitor.observe(None, 1, failure="deadline_exceeded")
    for _ in range(90):
        monitor.idle()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 2
    assert events[0]["outcome"] == "unknown"
    assert events[0]["cause"] == "child_timeout"
    assert not ({"counts", "moves", "provider_batches", "progress"} & events[0].keys())
    assert events[1]["kind"] == "idle"
    monkeypatch.setattr("sys.stdout", io.StringIO())
    monitor.observe({"status": "complete", "embeddings": {"pending": 0, "discovery_complete": False}}, .5)
    assert json.loads(sys.stdout.getvalue())["progress"] == {"pending": 0, "discovery_complete": 0}


def test_read_only_snapshot_preserves_expired_unresolved_move(registry_fixture):
    fixture = registry_fixture
    account = fixture.accounts[0].id
    with fixture.registry._connect() as db:
        db.execute("""INSERT INTO sorting_previews
                      (id,account_id,owner_id,binding,expires_at) VALUES ('preview',?,'alice','binding',100)""", (account,))
        db.execute("""INSERT INTO sorting_operations VALUES
                      ('operation','preview',?,'binding','key','[]',10,'running')""", (account,))
        db.execute("""INSERT INTO sorting_proposals VALUES
                      ('proposal','preview','INBOX',1,1,'Private folder',1)""")
        db.execute("INSERT INTO sorting_items VALUES ('operation','proposal',0,'sending',NULL,NULL)")
    before = fixture.registry.path.read_bytes()
    state = registry_snapshot(fixture.registry, ("alice", account), now=20)
    assert state["moves"]["expired_sending"] == 1
    assert state["moves"]["sending"] == 0
    assert fixture.registry.path.read_bytes() == before


def test_scrape_is_dedicated_bounded_and_unknown_when_read_fails(monkeypatch, registry_fixture, capsys):
    fixture = registry_fixture
    listen = Mock()
    monkeypatch.setattr(registry_monitoring, "start_http_server", listen)
    monkeypatch.delenv("ISH_REGISTRY_METRICS_PORT", raising=False)
    monitor = Monitor("index")
    monitor.start(fixture.registry, scope=("alice", fixture.accounts[0].id))
    listen.assert_not_called()
    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monkeypatch.setenv("ISH_REGISTRY_METRICS_ADDR", "0.0.0.0")
    monitor.start(fixture.registry, scope=("alice", fixture.accounts[0].id))
    listen.assert_not_called()
    monkeypatch.setenv("ISH_REGISTRY_METRICS_ADDR", "127.0.0.1")
    monitor.start(fixture.registry, scope=("alice", fixture.accounts[0].id))
    listen.assert_called_once_with(9112, addr="127.0.0.1", registry=monitor.metrics)
    monitor.observe({"status": "complete", "embeddings": {"pending": 0, "discovery_complete": False}}, .2)
    exposition = generate_latest(monitor.metrics).decode()
    assert 'ish_registry_snapshot_available{service="index"} 1.0' in exposition
    assert 'ish_registry_passes_total{mode="unknown",outcome="complete",service="index"} 1.0' in exposition
    assert "ish_training_accuracy" not in exposition and "alice" not in exposition

    monkeypatch.setattr(registry_monitoring, "registry_snapshot", Mock(side_effect=OSError("private path")))
    monitor.observe(None, .3)
    exposition = generate_latest(monitor.metrics).decode()
    assert 'ish_registry_snapshot_available{service="index"} 0.0' in exposition
    assert "ish_registry_provider_claims" not in exposition
    assert 'ish_registry_index_progress{kind="pending",service="index"} NaN' in exposition
    assert "private path" not in capsys.readouterr().out + exposition
    restarted = Monitor("index")
    restarted.start(fixture.registry, scope=("alice", fixture.accounts[0].id))
    assert "ish_registry_passes_total{" not in generate_latest(restarted.metrics).decode()


def test_models_are_scoped_and_scrapes_do_not_load_artifacts(automatic_fixture, monkeypatch):
    fixture = automatic_fixture
    settings(fixture, 0, automatic_sorting=True)
    prepare_model(fixture, 0)
    fixture.imap_factory.reset_mock()
    monkeypatch.setattr("ish.automatic_model.joblib.load", Mock(side_effect=AssertionError("model loaded")))
    account = fixture.accounts[0].id
    assert registry_snapshot(fixture.registry, ("alice", account), now=0)["models"]["compatible"] == 1
    settings(fixture, 0, ignore_folders=["Ignored"])
    assert registry_snapshot(fixture.registry, ("alice", account), now=0)["models"] == {
        "compatible": 0, "awaiting_folder_discovery": 1, "unavailable": 0,
    }
    assert registry_snapshot(fixture.registry, ("bob", fixture.accounts[1].id), now=0)["models"]["unavailable"] == 1
    fixture.imap_factory.assert_not_called()


def test_output_failure_and_exporter_failure_leave_observation_non_fatal(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("private path")

    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monkeypatch.setattr(registry_monitoring, "start_http_server", fail)
    monitor = Monitor("automatic")
    monitor.start(None)
    assert monitor.metrics is None
    monkeypatch.setattr("sys.stdout", Mock(write=fail))
    monitor.observe({"status": "complete", "examined": 2}, 1)
    monitor.idle()


def test_full_collector_pipe_does_not_block_pass_reporting(monkeypatch):
    import os
    from threading import Thread

    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monkeypatch.setattr(registry_monitoring, "start_http_server", Mock())
    monitor = Monitor("automatic")
    monitor.start(None)
    reader, writer = os.pipe()
    try:
        os.set_blocking(writer, False)
        while True:
            try:
                os.write(writer, b"x" * 512)
            except BlockingIOError:
                break
        os.set_blocking(writer, True)
        with os.fdopen(writer, "w", closefd=False) as stream:
            monkeypatch.setattr("sys.stdout", stream)
            task = Thread(target=monitor.observe,
                          args=({"status": "complete", "examined": 2}, 1), daemon=True)
            task.start()
            task.join(.5)
            blocked = task.is_alive()
            os.close(reader)
            reader = None
            task.join(2)
            assert not blocked
            assert os.get_blocking(writer)
            exposition = generate_latest(monitor.metrics).decode()
            assert 'kind="log",mode="unknown",outcome="dropped",service="automatic"} 1.0' in exposition
            assert 'kind="counts",mode="unknown",outcome="examined",service="automatic"} 2.0' in exposition
    finally:
        if reader is not None:
            os.close(reader)
        os.close(writer)


def test_empty_successful_passes_coalesce_without_hiding_failure_or_first_recovery(monkeypatch, capsys):
    now = [100]
    monkeypatch.setattr(registry_monitoring, "time", Mock(monotonic=lambda: now[0], time=lambda: now[0]))
    monkeypatch.setattr(registry_monitoring, "start_http_server", Mock())
    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monitor = Monitor("automatic")
    monitor.start(None)
    empty = {"status": "dry_run", "mode": "dry_run", "examined": 0, "decisions": {},
             "source_coverage_truncated": True, "limit_reached": True}
    for poll in range(6):
        now[0] = 100 + 30 * poll
        monitor.observe(empty, 1)
        monitor.idle()
    monitor.observe(None, 1, failure="deadline_exceeded")
    monitor.idle()
    monitor.observe(empty, 1)
    monitor.observe(dict(empty, examined=1, decisions={"low_confidence": 1}), 1)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event.get("outcome", "idle") for event in events] == ["dry_run"] * 3 + ["unknown", "dry_run", "dry_run"]
    assert all(event["limits"]["source_coverage_truncated"] for event in events if event["outcome"] == "dry_run")
    assert events[-1]["decisions"] == {"low_confidence": 1}
    assert any(sample.labels == dict(service="automatic", mode="dry_run", outcome="dry_run")
               and sample.name == "ish_registry_passes_total" and sample.value == 8
               for family in monitor.passes.collect() for sample in family.samples)
    for name in ("source_coverage_truncated", "limit_reached"):
        assert monitor.metrics.get_sample_value("ish_registry_observed_total", {
            "service": "automatic", "mode": "dry_run", "kind": "limit", "outcome": name,
        }) == 8


def test_scrape_recovers_after_exclusive_writer_releases_lock(registry_fixture):
    import time

    fixture = registry_fixture
    evidence = registry_monitoring._RegistryEvidence("index", fixture.registry, ("alice", fixture.accounts[0].id))
    with fixture.registry._connect() as writer:
        writer.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        metrics = list(evidence.collect())
        assert time.monotonic() - start < 1
        assert [(item.name, item.samples[0].value) for item in metrics] == [("ish_registry_snapshot_available", 0)]
    metrics = list(evidence.collect())
    assert metrics[0].samples[0].value == 1


def test_empty_collector_pipe_receives_uncertainty_even_if_details_do_not_fit(monkeypatch):
    import os
    from select import select

    reader, writer = os.pipe()
    try:
        with os.fdopen(writer, "w", closefd=False) as stream:
            monkeypatch.setattr("sys.stdout", stream)
            result = {"status": "partial", "issues": ["embedding_request_uncertain"], "indexed": 2}
            monitor = Monitor("index")
            monitor.observe(result, .1)
            assert select([reader], [], [], 1)[0]
            assert json.loads(os.read(reader, 4096))["issues"] == ["embedding_request_uncertain"]
            monkeypatch.setattr(os, "fpathconf", lambda *_: 200)
            result["provider_batches"] = dict.fromkeys(registry_monitoring._PROVIDER, 1)
            monitor.observe(result, .1)
            assert select([reader], [], [], 1)[0]
            emitted = json.loads(os.read(reader, 4096))
            assert emitted["outcome"] == "partial" and emitted["detail_omitted"] and emitted["uncertain"]
    finally:
        os.close(writer)
        os.close(reader)


def test_automatic_metrics_do_not_duplicate_index_snapshot_reads(monkeypatch, automatic_fixture):
    listen = Mock()
    snapshot = Mock(side_effect=AssertionError("automatic exporter read the registry"))
    monkeypatch.setattr(registry_monitoring, "start_http_server", listen)
    monkeypatch.setattr(registry_monitoring, "registry_snapshot", snapshot)
    monkeypatch.setenv("ISH_REGISTRY_METRICS_PORT", "9112")
    monitor = Monitor("automatic")
    monitor.start(automatic_fixture.registry)
    text = generate_latest(monitor.metrics).decode()
    snapshot.assert_not_called()
    assert "ish_registry_passes_total" in text
    assert "ish_registry_snapshot_available" not in text


def test_failed_training_exposes_only_aggregate_causes(tmp_path, monkeypatch, capsys):
    from ish.account_training import AccountTraining
    from test_account_training import corpus

    registry, account, _ = corpus(tmp_path, monkeypatch, capsys, 0, 36)
    training = AccountTraining(registry, "owner", account)
    published = training.run()
    assert published["status"] == "published"
    with registry._connect() as db:
        db.execute("DELETE FROM generated_training_vectors")
    attempt = training.run(force=True)
    observed = public_pass("training", attempt, .2)
    assert observed["outcome"] == "insufficient_examples"
    assert observed["training_exclusions"]["missing_vector"] == attempt["excluded"]["missing_vector"]
    assert sum(observed["training_deferrals"].values()) == 9
    assert "Filed/" not in json.dumps(observed) and account not in json.dumps(observed)
    assert training.report()["publication"] == published["publication"]

    event = public_pass("training", {"status": "fit_failed", "destination_assessment": {
        "Private/Folder": {"reason": "split_conflict", "repeated_deferral": True},
    }}, .2)
    assert event["training_repeated_deferrals"] == {"split_conflict": 1}
    assert "Private/Folder" not in json.dumps(event)


def test_importing_index_worker_does_not_eagerly_load_the_trainer(monkeypatch):
    from pathlib import Path
    import subprocess

    monkeypatch.delenv("ISH_REGISTRY_METRICS_PORT", raising=False)
    subprocess.run([sys.executable, "-c",
                    "import sys; import ish.index_cli; assert 'ish.account_training' not in sys.modules"],
                   cwd=Path(__file__).resolve().parents[1], check=True)
