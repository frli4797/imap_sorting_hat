"""Schedule registry-backed sorting passes in bounded, isolated workers."""

import argparse
import json
import logging
import os
import signal
import sqlite3
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event
from uuid import uuid4

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import time_remaining
from .account_registry import AccountRegistry
from .move_store import APPLY_SECONDS, MoveRequestError, MoveStore
from .preview_runner import DEADLINE_SECONDS, PreviewError, run_bounded
from .registry_monitoring import Monitor
from .settings import resolve_classification_thresholds

WORKERS = 4
LOGGER = logging.getLogger(__name__)


def due_accounts(registry, now):
    """Return enabled imported accounts whose independent schedule is due."""
    with registry._connect(read_only=True) as db:
        return db.execute(
            """SELECT a.owner_id, a.id FROM account_automation s
               JOIN accounts a ON a.id = s.account_id
               WHERE s.enabled = 1 AND s.next_at <= ? ORDER BY s.next_at, a.id""",
            (now,),
        ).fetchall()


def _reserve_pass(registry, owner, account, now):
    """Advance the durable schedule before loading a model or contacting IMAP."""
    with registry._connect() as db:
        return bool(db.execute(
            """UPDATE account_automation SET next_at = ? + interval_seconds
               WHERE account_id = ? AND enabled = 1 AND next_at <= ?
                 AND EXISTS (SELECT 1 FROM accounts WHERE id = ? AND owner_id = ?)""",
            (now, account, now, account, owner),
        ).rowcount)


def _sort_account(registry, service, owner, account, snapshot, allow_live):
    """Compute one read-only pass and conditionally hand it to shared move dispatch."""
    from .automatic_model import load_model, verify_publication
    from .automatic_prediction import predict_sorting
    from .automatic_state import AutomaticState
    from .move_apply import apply_operation

    deadline = time.monotonic() + DEADLINE_SECONDS
    dry_run = snapshot.effective_dry_run or not allow_live or not snapshot.automatic_live_moves_possible
    thresholds, invalid = resolve_classification_thresholds(snapshot.base_settings | snapshot.values, os.environ)
    if invalid:
        raise PreviewError("configuration_invalid")
    model = load_model(registry, owner, account, snapshot.revision)
    config, revision = service.network_config(
        owner, account, require_imported=True, expected_revision=snapshot.revision,
        require_writable=not dry_run,
    )
    state = AutomaticState(registry, owner, account, config, dry_run=dry_run)
    result = predict_sorting(registry, owner, account, config, deadline, state, model, thresholds)
    with registry._connect(read_only=True) as db:
        db.execute("BEGIN")
        verify_publication(db, registry, owner, account, revision, model.publication)
    state.save()
    time_remaining(deadline)
    summary = {
        "status": "dry_run" if dry_run else "complete",
        "mode": "dry_run" if dry_run else "live",
        "decisions": result.get("decision_reasons", {}),
        "model_publication": model.publication,
        "source_coverage_truncated": result["source_coverage_truncated"],
        "limit_reached": result["limit_reached"],
        **result["counts"],
    }
    if dry_run or not result["counts"]["proposed"]:
        return summary

    store = MoveStore(registry)
    store.learn_mailbox_binding(config)
    result["_configuration_revision"] = revision
    published = store.publish(owner, account, result, automatic=True)
    selection = [item["proposal_id"] for item in published["decisions"] if "proposal_id" in item]
    key = f"automatic-{uuid4()}"
    operation, created = store.start(owner, account, published["preview_id"], selection, key, automatic=True)
    if created:
        # Emit the recovery key before dispatch, including if the worker is killed afterwards.
        print(f"Automatic move operation {key} for account {account}.", file=sys.stderr, flush=True)
        apply_operation(registry, operation, allow_automatic=allow_live)
        record = store.get_operation(owner, account, key)
        summary.update(operation_id=key, outcomes=[
            {"status": item["status"], "reason": item["reason"]} for item in record["items"]
        ])
    return summary


def run_account(registry, owner, account, *, now=None, allow_live=False):
    """Run at most one due pass and report only sanitized status and counts."""
    service = AccountConfigurationService(registry)
    try:
        with service.operation_lock("automatic-pass", account):
            if not _reserve_pass(registry, owner, account, time.time() if now is None else now):
                return {"status": "not_due"}
            snapshot = service.resolve(owner, account, require_imported=True)
            if not snapshot.automation["automatic_sorting"]:
                return {"status": "not_due"}
            return _sort_account(registry, service, owner, account, snapshot, allow_live)
    except (PreviewError, ConfigurationError, MoveRequestError) as exc:
        return {"status": exc.code}
    except (OSError, sqlite3.Error, ValueError):
        return {"status": "automatic_pass_failed"}


def _run_child(registry, owner, account, allow_live):
    """Enforce a wall-clock limit even for blocked network and library calls."""
    return run_bounded(
        "ish.automatic_sorting", [str(registry.path), owner, account, allow_live],
        timeout=DEADLINE_SECONDS + APPLY_SECONDS + 5, forward_stderr=True,
    )


def serve(registry, *, allow_live, stopped, monitor=None):
    """Supervise independent passes with bounded concurrency until shutdown."""
    running = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as workers:
        while True:
            for account, (task, started) in list(running.items()):
                if task.done():
                    failure = None
                    try:
                        result = task.result()
                    except PreviewError as exc:
                        result = None
                        failure = exc.code
                    if result is not None and "model_publication" in result:
                        # Keep publication-to-decision correlation in restricted stderr.
                        LOGGER.info("Account %s %s", account, json.dumps(result))
                    if monitor is not None:
                        monitor.observe(result, time.monotonic() - started, failure=failure)
                    del running[account]
            if stopped.is_set() and not running:
                return
            if not stopped.is_set() and len(running) < WORKERS:
                for owner, account in due_accounts(registry, time.time()):
                    if account not in running and not stopped.is_set():
                        started = time.monotonic()
                        running[account] = (workers.submit(_run_child, registry, owner, account, allow_live), started)
                        if len(running) >= WORKERS:
                            break
            if stopped.is_set():
                # Continue to collect completed work after the signal.
                wait([task for task, _ in running.values()], timeout=1, return_when=FIRST_COMPLETED)
            else:
                if monitor is not None and not running:
                    monitor.idle()
                stopped.wait(1)


def main(argv):
    """Start the operator daemon with automatic live moves blocked by default."""
    parser = argparse.ArgumentParser(prog="ish automatic", description="Sort imported accounts on independent schedules")
    parser.add_argument("--registry", type=Path, default=os.environ.get("ISH_ACCOUNT_REGISTRY"),
                        required=not os.environ.get("ISH_ACCOUNT_REGISTRY"))
    parser.add_argument("--allow-live-moves", action="store_true",
                        help="Allow opted-in accounts to move mail after stopping their legacy sorters")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    registry = AccountRegistry(args.registry)
    stopped = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stopped.set())
    try:
        registry.check_schema()
        monitor = Monitor("automatic")
        monitor.start(registry)
        serve(registry, allow_live=args.allow_live_moves, stopped=stopped, monitor=monitor)
    except (OSError, sqlite3.Error, ValueError):
        LOGGER.error("Could not access the account registry.")
        return 1
    return 0


def _worker():
    """Run one scheduled pass without logging provider request details."""
    logging.disable(logging.CRITICAL)
    path, owner, account, allow_live = json.load(sys.stdin)
    try:
        result = run_account(AccountRegistry(path), owner, account, allow_live=allow_live)
    except Exception:
        result = {"status": "automatic_pass_failed"}
    print(json.dumps({"result": result}, allow_nan=False))


if __name__ == "__main__":
    _worker()
