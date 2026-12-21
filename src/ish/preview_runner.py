"""Run an account preview in an isolated, time-limited child process."""

import json
import subprocess
import sys

DEADLINE_SECONDS = 20
MAX_DESTINATIONS = 24

ERRORS = {
    "configuration_invalid": (422, "Account settings could not be used for preview."),
    "import_required": (422, "Import this account before running the worker."),
    "configuration_changed": (409, "Account settings changed during the simulation. Run it again."),
    "account_not_found": (404, "Account not found."),
    "host_not_allowed": (422, "This IMAP host is not allowed by the server."),
    "host_policy_invalid": (503, "The server's IMAP destination policy is invalid."),
    "credential_required": (422, "Enter a new password for this IMAP login."),
    "credential_unavailable": (503, "The IMAP credential provider is unavailable."),
    "discovery_failed": (502, "Current mailbox folders could not be discovered."),
    "sources_unavailable": (422, "No configured source folders are available to scan."),
    "uidvalidity_unavailable": (502, "Mailbox UIDVALIDITY is missing or changed during the preview."),
    "mailbox_read_failed": (502, "The preview could not read the mailbox."),
    "destination_limit_exceeded": (422, f"Sorting preview supports up to {MAX_DESTINATIONS} leaf destinations. Select fewer and try again."),
    "training_unavailable": (422, "Current destinations could not provide enough training data."),
    "embedding_failed": (502, "The preview could not obtain embeddings."),
    "deadline_exceeded": (504, "The sorting preview exceeded its deadline."),
    "preview_failed": (502, "The sorting preview could not be completed."),
}


class PreviewError(Exception):
    """Carry a non-sensitive preview failure code across the worker boundary."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def run_preview(registry, owner: str, account: str, *, include_review=False, after=(0, 0, 0)) -> dict:
    """Run one preview and kill the worker if any phase blocks past the deadline."""
    return run_bounded("ish.sorting_preview", [str(registry.path), owner, account, include_review, after])


def run_bounded(module, params, *, timeout=None, forward_stderr=False):
    """Run a bounded account job without exposing inputs in arguments."""
    try:
        process = subprocess.run(
            [sys.executable, "-m", module],
            input=json.dumps(params), stdout=subprocess.PIPE, stderr=None if forward_stderr else subprocess.DEVNULL,
            text=True, timeout=DEADLINE_SECONDS if timeout is None else timeout, check=True,
        )
        envelope = json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        raise PreviewError("deadline_exceeded") from None
    except (subprocess.CalledProcessError, OSError, ValueError):
        raise PreviewError("preview_failed") from None
    if isinstance(envelope, dict):
        code = envelope.get("error")
        if isinstance(code, str) and code in ERRORS:
            raise PreviewError(code)
        if isinstance(envelope.get("result"), dict):
            return envelope["result"]
    raise PreviewError("preview_failed")
