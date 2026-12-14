"""Enforce a wall-clock deadline around the approved move worker."""

import json
import subprocess
import sys

from .move_store import APPLY_SECONDS


def run_apply(registry, operation):
    """Run the worker with no output or credentials in its command arguments."""
    subprocess.run(
        [sys.executable, "-m", "ish.move_apply"],
        input=json.dumps([str(registry.path), operation]), text=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=APPLY_SECONDS, check=True,
    )
