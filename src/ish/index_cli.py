"""Run explicit index passes and record operator-confirmed corrections."""

import argparse
from collections import Counter
import json
import logging
import os
from pathlib import Path
import signal
import sqlite3
import sys
from threading import Event
import time

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_indexing import (
    EMBEDDINGS_PER_PASS, PASS_SECONDS, POLL_EMBEDDINGS_PER_PASS, embedding_adapter, index_account, retry_unreadable,
)
from .account_registry import AccountRegistry
from .index_library import confirm_correction, indexed_examples
from .preview_runner import PreviewError, run_bounded
from .registry_monitoring import Monitor

LOGGER = logging.getLogger(__name__)


def _poll(registry, owner, account, stopped, once, *, key_file=None, limit=0, monitor=None):
    """Run isolated passes on the account cadence without involving the sorter."""
    registry.check_schema()
    if monitor is not None:
        monitor.start(registry, scope=(owner, account))
    while not stopped.is_set():
        started = time.monotonic()
        args = [str(registry.path), owner, account, str(key_file) if key_file else None, limit]
        if monitor is not None:
            args.append(True)
        failure = observed = None
        try:
            result = observed = run_bounded(
                "ish.index_cli", args,
                timeout=PASS_SECONDS + (35 if key_file else 5),
            )
        except PreviewError as exc:
            failure = exc.code
            result = {"status": failure}
        if once:
            print(json.dumps(result))
            return 0 if result["status"] == "complete" else 1
        if monitor is not None:
            monitor.observe(observed, time.monotonic() - started, failure=failure)
        snapshot = AccountConfigurationService(registry).resolve(owner, account, require_imported=True)
        interval = snapshot.automation["poll_interval_seconds"]
        delay = .1 if result.get("backlog") else interval - (time.monotonic() - started)
        stopped.wait(max(.1, delay))
    return 0


def main(argv):
    """Expose persistent indexing, observation inspection and label confirmation."""
    parser = argparse.ArgumentParser(
        prog="ish index",
        epilog="Read embeddings.pending and embeddings.discovery_complete together to check embedding progress.",
    )
    parser.add_argument("--registry", type=Path, default=os.environ.get("ISH_ACCOUNT_REGISTRY"),
                        required=not os.environ.get("ISH_ACCOUNT_REGISTRY"))
    parser.add_argument("--owner", required=True)
    parser.add_argument("--account", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (("once", "Run one bounded read-only pass"),
                               ("poll", "Repeat read-only passes on the account cadence")):
        work = commands.add_parser(command, help=help_text)
        work.add_argument("--allow-provider", action="store_true", help="Allow the selected embedding provider")
        work.add_argument("--embedding-key-file", type=Path, help="Private file containing the provider key")
        work.add_argument("--embedding-limit", type=int, help="Maximum provider attempts per pass")
    reset = commands.add_parser("reset-provider", help="Resume paid requests after fixing a provider stop")
    reset.add_argument("--embedding-key-file", type=Path, required=True)
    commands.add_parser("retry-unreadable", help="Re-enable bounded reads for quarantined index UIDs")
    commands.add_parser("observations", help="List copy IDs and label states")
    confirm = commands.add_parser("confirm", help="Record a verified manual move as a label correction")
    confirm.add_argument("--previous", type=int, required=True, help="Observation ID in the former folder")
    confirm.add_argument("--replacement", type=int, required=True, help="Observation ID in the new folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    registry = AccountRegistry(args.registry)
    try:
        if args.command in ("once", "poll"):
            key_file = args.embedding_key_file
            limit = args.embedding_limit
            if args.allow_provider:
                maximum = EMBEDDINGS_PER_PASS if args.command == "once" else POLL_EMBEDDINGS_PER_PASS
                if key_file is None or limit is None or not 1 <= limit <= maximum:
                    parser.error(f"--allow-provider requires a key file and a limit from 1 to {maximum}")
            elif key_file is not None or limit is not None:
                parser.error("Embedding provider options require --allow-provider")
            stopped = Event()
            for signum in (signal.SIGINT, signal.SIGTERM):
                signal.signal(signum, lambda *_: stopped.set())
            options = {"key_file": key_file, "limit": limit or 0}
            if args.command == "poll":
                options["monitor"] = Monitor("index")
            return _poll(registry, args.owner, args.account, stopped, once=args.command == "once", **options)
        if args.command == "reset-provider":
            from .registry_embeddings import reset_provider_stop

            reset_provider_stop(registry, args.owner, args.account, args.embedding_key_file)
        elif args.command == "retry-unreadable":
            retry_unreadable(registry, args.owner, args.account)
        elif args.command == "observations":
            for copy in indexed_examples(registry, args.owner, args.account):
                print(json.dumps({"id": copy.observation_id, "folder": copy.folder, "uidvalidity": copy.uidvalidity,
                                  "uid": copy.uid, "absent_checks": copy.absent_checks,
                                  "state": copy.state, "label": copy.label}))
        else:
            confirm_correction(registry, args.owner, args.account, args.previous, args.replacement, time.time())
    except (ConfigurationError, PreviewError) as exc:
        LOGGER.error("%s", exc.code)
        return 1
    except (OSError, sqlite3.Error, ValueError):
        LOGGER.error("Could not access the account index.")
        return 1
    return 0


def _worker():
    """Report only sanitized results from an isolated indexing pass."""
    logging.disable(logging.CRITICAL)
    path, owner, account, key_file, limit, *observed = json.load(sys.stdin)
    batches = Counter() if observed else None
    try:
        select, ensure = embedding_adapter(key_file=Path(key_file) if key_file else None, limit=limit,
                                           batch_outcomes=batches)
        result = index_account(AccountRegistry(path), owner, account, select_profile=select, ensure_embeddings=ensure)
    except PreviewError as exc:
        result = {"status": exc.code}
    except Exception:
        result = {"status": "index_pass_failed"}
    if batches is not None:
        result["provider_batches"] = {name: count for name, count in batches.items() if not name.startswith("local:")}
        result["provider_deferrals"] = {name[6:]: count for name, count in batches.items() if name.startswith("local:")}
    print(json.dumps({"result": result}, allow_nan=False))


if __name__ == "__main__":
    _worker()
