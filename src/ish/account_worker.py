"""Operator-invoked single-account sorting simulation."""

import argparse
import json
import logging
import os
import sqlite3
import sys
from pathlib import Path
from time import monotonic

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import time_remaining
from .account_registry import AccountRegistry, REGISTRY_APPLICATION_ID, REGISTRY_SCHEMA_VERSION
from .preview_runner import DEADLINE_SECONDS, ERRORS, PreviewError, run_bounded


def simulate_account(registry, account):
    """Run the same sorter preview computation without storing proposals or training data."""
    from .sorting_preview import simulate_sorting, sorting_account_config

    deadline = monotonic() + DEADLINE_SECONDS
    with registry._connect(read_only=True) as db:
        if db.execute("PRAGMA application_id").fetchone()[0] != REGISTRY_APPLICATION_ID:
            raise PreviewError("configuration_invalid")
        row = db.execute("SELECT owner_id FROM accounts WHERE id = ?", (account,)).fetchone()
        if row is None:
            raise PreviewError("account_not_found")
        owner, = row
        if db.execute("PRAGMA user_version").fetchone()[0] not in (5, 6, REGISTRY_SCHEMA_VERSION):
            raise PreviewError("import_required")
    config, revision = sorting_account_config(registry, owner, account, require_imported=True)
    config["dry_run"] = True
    result = simulate_sorting(config, deadline)
    try:
        latest = AccountConfigurationService(registry).resolve(owner, account, require_imported=True)
    except ConfigurationError as exc:
        raise PreviewError(exc.code) from None
    if latest.revision != revision:
        raise PreviewError("configuration_changed")
    time_remaining(deadline)
    return {"account_id": account, "dry_run": True,
            **{key: value for key, value in result.items() if not key.startswith("_")}}


def main(argv):
    """Parse operator arguments and supervise a single read-only pass."""
    parser = argparse.ArgumentParser(prog="ish worker", description="Simulate sorting for one imported account")
    parser.add_argument("--account", required=True, help="Imported account ID")
    parser.add_argument("--registry", type=Path, default=os.environ.get("ISH_ACCOUNT_REGISTRY"),
                        required=not os.environ.get("ISH_ACCOUNT_REGISTRY"))
    args = parser.parse_args(argv)
    try:
        registry = AccountRegistry(args.registry)
        result = run_bounded("ish.account_worker", [str(registry.path), args.account])
    except PreviewError as exc:
        print(ERRORS[exc.code][1], file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("Could not access the account registry.", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


def _worker():
    """Pass safe result data to the supervising CLI over stdout."""
    logging.disable(logging.CRITICAL)
    try:
        path, account = json.load(sys.stdin)
        envelope = {"result": simulate_account(AccountRegistry(path), account)}
    except PreviewError as exc:
        envelope = {"error": exc.code}
    except (OSError, ValueError, sqlite3.Error):
        envelope = {"error": "configuration_invalid"}
    except Exception:
        envelope = {"error": "preview_failed"}
    print(json.dumps(envelope, allow_nan=False))


if __name__ == "__main__":
    _worker()
