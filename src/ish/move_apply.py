"""Revalidate approved moves and send one native UID MOVE at a time."""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from .account_mailbox import (
    account_connection, discover_folders, mailbox_binding, read_config, time_remaining, uid_field,
)
from .account_registry import AccountRegistry
from .move_store import APPLY_SECONDS, MoveStore
from .preview_runner import PreviewError
from .settings import configured_dry_run
from .sorting_decision import destination_rejection

_COPYUID_VALUES = re.compile(rb"([0-9]+) ([0-9]+(?::[0-9]+)?) ([0-9]+(?::[0-9]+)?)")
_TAGGED_COPYUID = re.compile(rb"\[COPYUID ([^\]]+)\]", re.IGNORECASE)


class StaleMove(Exception):
    """Carry a non-sensitive reason for rejecting an item before sending."""


def _validate_item(imap, folders, item, deadline, *, readonly):
    """Check current policy, both UID namespaces, and the message's current flags."""
    source = item["source_folder"]
    destination = item["destination"]
    rejection = destination_rejection(source, destination, folders.move_targets)
    if rejection or source not in folders.scan_folders:
        raise StaleMove(rejection or "source_unavailable")

    time_remaining(deadline)
    selected = imap.select_folder(source, readonly=readonly)
    if uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable") != item["uidvalidity"]:
        raise StaleMove("source_generation_changed")
    if b"UIDNOTSTICKY" in selected or (not readonly and b"READ-ONLY" in selected):
        raise StaleMove("source_not_writable")
    time_remaining(deadline)
    status = imap.folder_status(destination, ["UIDVALIDITY"])
    if uid_field(status, b"UIDVALIDITY", "uidvalidity_unavailable") != item["destination_uidvalidity"]:
        raise StaleMove("destination_generation_changed")
    time_remaining(deadline)
    status = imap.folder_status(source, ["UIDVALIDITY"])
    if uid_field(status, b"UIDVALIDITY", "uidvalidity_unavailable") != item["uidvalidity"]:
        raise StaleMove("source_generation_changed")
    time_remaining(deadline)
    flags = imap.fetch([item["uid"]], ["FLAGS"]).get(item["uid"], {}).get(b"FLAGS")
    if flags is None or any(flag.upper() in (b"\\SEEN", b"\\DELETED") for flag in flags):
        raise StaleMove("message_no_longer_eligible")
    return _persistent_flags(flags)


def _persistent_flags(flags):
    """Compare case-insensitive message flags except the session-only Recent flag."""
    return {flag.upper() for flag in flags} - {b"\\RECENT"}


def _verify_destination_flags(imap, item, destination_uid, expected, deadline):
    """Find the acknowledged UID in its generation and read its persistent flags."""
    destination = item["destination"]
    validity = item["destination_uidvalidity"]
    try:
        time_remaining(deadline)
        selected = imap.select_folder(destination, readonly=True)
        if uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            return "destination_flags_unavailable"
        time_remaining(deadline)
        flags = imap.fetch([destination_uid], ["FLAGS"]).get(destination_uid, {}).get(b"FLAGS")
        time_remaining(deadline)
        current = imap.folder_status(destination, ["UIDVALIDITY"])
        if flags is None or uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            return "destination_flags_unavailable"
        return None if _persistent_flags(flags) == expected else "destination_flags_changed"
    except Exception:
        return "destination_flags_unavailable"


def _writable_config(path, binding):
    """Check dry-run and the authorized mailbox binding without opening IMAP."""
    config = read_config(path)
    try:
        dry_run = configured_dry_run(config)
    except ValueError:
        raise StaleMove("configuration_invalid") from None
    # Match the sorter's CLI: the presence of ISH_DRY_RUN enables simulation.
    if dry_run or "ISH_DRY_RUN" in os.environ:
        raise StaleMove("dry_run_enabled")
    if mailbox_binding(config) != binding:
        raise StaleMove("mailbox_binding_changed")
    return config


def _single_uid(value):
    """Parse a single UID, accepting the equivalent singleton range."""
    first, separator, last = value.partition(b":")
    parsed = int(first)
    if 1 <= parsed < 2 ** 32 and (not separator or int(last) == parsed):
        return parsed
    return None


def _move_with_evidence(imap, item):
    """Return a destination UID only when a successful MOVE has matching COPYUID."""
    # IMAPClient exposes MOVE but not untagged response codes. imaplib.response
    # consumes COPYUID values so evidence from an earlier command cannot be reused.
    imap._imap.response("COPYUID")
    tagged = imap.move([item["uid"]], item["destination"])
    _, unsolicited = imap._imap.response("COPYUID")
    responses = [value for value in unsolicited if value is not None]
    if isinstance(tagged, bytes):
        responses.extend(_TAGGED_COPYUID.findall(tagged))
    destination_uids = set()
    for value in responses:
        matched = _COPYUID_VALUES.fullmatch(value.strip())
        if matched is None:
            return None
        generation, source, destination = matched.groups()
        uid = _single_uid(destination)
        if int(generation) != item["destination_uidvalidity"] or _single_uid(source) != item["uid"] or uid is None:
            return None
        destination_uids.add(uid)
    return next(iter(destination_uids)) if len(destination_uids) == 1 else None


def _reject(store, operation, item, reason, status="stale"):
    """Record a sanitized validation failure before dispatch."""
    store.record(operation, item, status, reason)


def apply_operation(registry, operation):
    """Validate the entire batch before durably claiming and sending any item."""
    store = MoveStore(registry)
    work = store.load_for_execution(operation)
    if work is None:
        return
    owner, account, binding, expiry, items = work
    deadline = time.monotonic() + APPLY_SECONDS
    current = items[0]
    try:
        path = registry.get_preview_config(owner, account)
        if path is None or time.time() >= expiry:
            raise StaleMove("preview_unavailable")
        config = _writable_config(path, binding)

        with account_connection(config, deadline) as imap:
            if b"MOVE" not in imap.capabilities():
                _reject(store, operation, current, "native_move_required", "unsupported")
                return

            folders = discover_folders(imap, config, deadline)
            for current in items:
                _validate_item(imap, folders, current, deadline, readonly=True)

            for current in items:
                config = _writable_config(path, binding)
                folders = discover_folders(imap, config, deadline)
                source_flags = _validate_item(imap, folders, current, deadline, readonly=False)
                _writable_config(path, binding)
                time_remaining(deadline)
                if not store.claim(operation, current):
                    raise StaleMove("dispatch_unavailable")
                try:
                    destination_uid = _move_with_evidence(imap, current)
                except Exception:
                    destination_uid = None
                if destination_uid is None:
                    store.record(operation, current, "outcome_unknown", "acknowledgment_unavailable")
                    return
                if not store.record(operation, current, "acknowledged", destination_uid=destination_uid):
                    return
                failure = _verify_destination_flags(imap, current, destination_uid, source_flags, deadline)
                if failure:
                    store.record(operation, current, "flags_unverified", failure, destination_uid)
                    return
                store.record(operation, current, "applied", destination_uid=destination_uid)
    except StaleMove as exc:
        _reject(store, operation, current, str(exc))
    except PreviewError as exc:
        _reject(store, operation, current, exc.code)
    except Exception:
        # A fault after a send claim must be recovered as unknown, never as stale.
        _reject(store, operation, current, "mailbox_validation_failed")
    finally:
        store.finish(operation)


def main():
    """Execute a registered operation inside the API's isolated worker."""
    logging.disable(logging.CRITICAL)
    registry_path, operation = json.load(sys.stdin)
    apply_operation(AccountRegistry(Path(registry_path)), operation)


if __name__ == "__main__":
    main()
