"""Check the old and new sorter YAML offline without echoing any values."""

import sys
from pathlib import Path

import yaml


def read_config(raw):
    """Reject malformed input with a diagnostic that cannot include a secret."""
    try:
        config = yaml.safe_load(raw)
        if not isinstance(config, dict):
            raise ValueError
        return config
    except Exception:
        raise SystemExit("Check both settings files in a private editor.") from None


def check_settings(old, new):
    """Allow credential rotation while preserving mailbox identity and folder policy."""
    for config in (old, new):
        if config.get("data_directory", "") != "":
            raise SystemExit("Use the full migration guide for custom data directories.")
    if new.get("dry_run", False) is not False:
        raise SystemExit("The live overlay requires dry_run to be absent or false.")
    for key in ("host", "username", "password", "openai_api_key"):
        if not isinstance(new.get(key), str) or not new[key].strip():
            raise SystemExit(f"Missing or invalid {key}.")
    for key in ("password", "openai_api_key"):
        if new[key] == old.get(key):
            raise SystemExit(f"Replace the exposed {key} before the trial.")
    for key in (old.keys() | new.keys()) - {"password", "openai_api_key"}:
        if key not in old or key not in new or old[key] != new[key]:
            raise SystemExit("Only the two credentials may change during the upgrade.")
    for key in ("source_folders", "destination_folders"):
        if not isinstance(new.get(key), list) or not new[key]:
            raise SystemExit(f"Check {key}.")


if __name__ == "__main__":
    check_settings(read_config(sys.stdin.buffer.read()), read_config(Path(sys.argv[1]).read_bytes()))
    print("Both credentials changed. Mailbox and folder settings match the backup.")
