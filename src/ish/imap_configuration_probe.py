"""Bounded read-only login and folder discovery for an authorized account."""

import json
import logging
import subprocess
import sys
from pathlib import Path
from time import monotonic

from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_mailbox import account_connection, discover_folders
from .account_registry import AccountRegistry
from .preview_runner import ERRORS, PreviewError

PROBE_SECONDS = 12


def probe_account(registry, owner, account, action, settings):
    """Authenticate and optionally LIST; open no mail contents or embedding services."""
    deadline = monotonic() + PROBE_SECONDS
    config, _ = AccountConfigurationService(registry).network_config(owner, account, settings)
    try:
        with account_connection(config, deadline) as imap:
            if action == "test":
                return {"connected": True}
            folders = discover_folders(imap, config, deadline)
            return {
                "connected": True,
                "folders": [folder.name for folder in folders.available_folders if folder.selectable],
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
