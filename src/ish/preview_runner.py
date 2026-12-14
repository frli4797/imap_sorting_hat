"""Run an account preview in an isolated, time-limited child process."""

import json
import subprocess
import sys
from pathlib import Path

DEADLINE_SECONDS = 20

ERRORS = {
    "configuration_invalid": (422, "Account settings could not be used for preview."),
    "discovery_failed": (502, "Current mailbox folders could not be discovered."),
    "sources_unavailable": (422, "No configured source folders are available to scan."),
    "uidvalidity_unavailable": (502, "Mailbox UIDVALIDITY is missing or changed during the preview."),
    "mailbox_read_failed": (502, "The preview could not read the mailbox."),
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


def run_preview(config: Path) -> dict:
    """Run one preview and kill the worker if any phase blocks past the deadline."""
    try:
        # Keep paths and settings out of command arguments and worker output.
        process = subprocess.run(
            [sys.executable, "-m", "ish.sorting_preview"],
            input=str(config), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=DEADLINE_SECONDS, check=True,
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
