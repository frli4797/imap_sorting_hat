"""Bounded read-only login and folder discovery for an authorized account."""

import json
import logging
import subprocess
import sys
from pathlib import Path
from time import monotonic

from .account_configuration import AccountConfigurationService, ConfigurationError, PROPOSED_FIELDS
from .account_mailbox import account_connection, discover_folders
from .account_registry import AccountRegistry
from .preview_runner import ERRORS, PreviewError

PROBE_SECONDS = 12


def probe_revision(payload):
    """Require a settings snapshot for every caller-supplied password."""
    revision = payload.get("revision")
    if ("password" in payload or "revision" in payload) and (
        not isinstance(revision, str) or len(revision) != 64
    ):
        raise ConfigurationError(400, "revision_required", "Supply the current configuration revision.")
    if set(payload) - (PROPOSED_FIELDS | {"revision"}):
        raise ConfigurationError(422, "configuration_invalid", "Choose valid IMAP settings to test.")
    return revision


def probe_account(registry, owner, account, action, settings):
    """Authenticate and optionally LIST; open no mail contents or embedding services."""
    deadline = monotonic() + PROBE_SECONDS
    revision = probe_revision(settings)
    changes = {key: value for key, value in settings.items() if key != "revision"}
    try:
        config, _ = AccountConfigurationService(registry).network_config(
            owner, account, changes, expected_revision=revision,
        )
    except ConfigurationError as exc:
        if exc.code == "configuration_changed":
            raise ConfigurationError(409, exc.code, "The account settings changed. Reload IMAP settings and try again.") from None
        raise
    try:
        with account_connection(config, deadline) as imap:
            if action == "test":
                return {"connected": True}
            folders = discover_folders(imap, config, deadline)
            effective = (
                dict.fromkeys(folders.scan_folders, "source")
                | dict.fromkeys(folders.move_targets, "destination")
                | dict.fromkeys(folders.ignored_folders, "ignored")
            )
            return {
                "connected": True,
                "folders": [folder.name for folder in folders.available_folders if folder.selectable],
                "hierarchy": [
                    {
                        "name": folder.name, "delimiter": folder.delimiter, "selectable": folder.selectable,
                        "effective": effective.get(folder.name, "unassigned"),
                    }
                    for folder in folders.available_folders
                ],
                "resolved": {
                    "source_folders": folders.scan_folders,
                    "destination_folders": folders.move_targets,
                },
            }
    except PreviewError as exc:
        status, message = ERRORS[exc.code]
        raise ConfigurationError(status, exc.code, message) from None


def run_probe(registry, owner, account, action, settings):
    """Run a bounded isolated probe and pass proposed secrets only over stdin."""
    try:
        process = subprocess.run(
            [sys.executable, "-m", "ish.imap_configuration_probe"],
            input=json.dumps([str(registry.path), owner, account, action, settings]),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=PROBE_SECONDS, check=True,
        )
        envelope = json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        raise ConfigurationError(504, "deadline_exceeded", "The IMAP check exceeded its deadline.") from None
    except (OSError, ValueError, subprocess.CalledProcessError):
        raise ConfigurationError(502, "imap_probe_failed", "The IMAP check failed.") from None
    if "error" in envelope:
        status, code, message = envelope["error"]
        raise ConfigurationError(status, code, message)
    return envelope["result"]


def main():
    """Execute one supervised probe without logging provider errors or arguments."""
    logging.disable(logging.CRITICAL)
    registry_path, owner, account, action, settings = json.load(sys.stdin)
    try:
        payload = {"result": probe_account(AccountRegistry(Path(registry_path)), owner, account, action, settings)}
    except ConfigurationError as exc:
        payload = {"error": [exc.status, exc.code, str(exc)]}
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
