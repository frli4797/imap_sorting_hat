"""Revalidate approved moves and send one native UID MOVE at a time."""

import json
import logging
import re
import sys
import time
from pathlib import Path

from .account_mailbox import (
    account_connection, discover_folders, mailbox_binding, time_remaining, uid_field,
)
from .account_configuration import AccountConfigurationService, ConfigurationError
from .account_registry import AccountRegistry
from .folders import mailbox_name_key
from .index_library import verify_source_evidence
from .move_message_id import MESSAGE_ID_FETCH, MESSAGE_ID_SECTION
from .move_store import APPROVE_SUGGESTIONS, APPLY_SECONDS, CONFIRMATION_VERSION, FILE, MoveStore
from .preview_runner import PreviewError
from .sorting_decision import destination_rejection

_COPYUID_VALUES = re.compile(rb"([0-9]+) ([0-9]+(?::[0-9]+)?) ([0-9]+(?::[0-9]+)?)")
_TAGGED_COPYUID = re.compile(rb"\[COPYUID ([^\]]+)\]", re.IGNORECASE)


class StaleMove(Exception):
    """Carry a non-sensitive reason for rejecting an item before sending."""


def _validate_item(imap, folders, item, deadline, *, readonly, allow_read=False):
    """Check MOVE eligibility and capture optional evidence on the final fetch."""
    source = item["source_folder"]
    destination = item["destination"]
    rejection = destination_rejection(source, destination, folders.move_targets)
    if rejection or mailbox_name_key(source) not in map(mailbox_name_key, folders.scan_folders):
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
    uid = item["uid"]
    fetched = imap.fetch([uid], ["FLAGS"] if readonly else ["FLAGS", MESSAGE_ID_FETCH])
    fields = fetched.get(uid, {})
    flags = fields.get(b"FLAGS")
    if not readonly and (not isinstance(flags, tuple) or any(not isinstance(flag, bytes) or not flag for flag in flags)):
        raise StaleMove("message_no_longer_eligible")
    unavailable = (b"\\DELETED",) if allow_read else (b"\\SEEN", b"\\DELETED")
    if flags is None or any(flag.upper() in unavailable for flag in flags):
        raise StaleMove("message_no_longer_eligible")
    # IMAPClient can key UID-less responses by sequence. Keep evidence only
    # when the parsed key and reported sequence are distinguishable.
    seq = fields.get(b"SEQ")
    attributable = not readonly and len(fetched) == 1 and type(seq) is int and 0 < seq < uid
    return _persistent_flags(flags), fields.get(MESSAGE_ID_SECTION) if attributable else None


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
        if b"UIDNOTSTICKY" in selected:
            return "destination_verification_failed"
        if uid_field(selected, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            return "destination_generation_changed"
        time_remaining(deadline)
        flags = imap.fetch([destination_uid], ["FLAGS"]).get(destination_uid, {}).get(b"FLAGS")
        time_remaining(deadline)
        current = imap.folder_status(destination, ["UIDVALIDITY"])
        if uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != validity:
            return "destination_generation_changed"
        if flags is None:
            return "destination_flags_unavailable"
        return None if _persistent_flags(flags) == expected else "destination_flags_changed"
    except Exception:
        return "destination_verification_failed"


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


def verify_training_folders(imap, folders, generations, deadline):
    """Match canonical model labels to current, verified IMAP folder names."""
    names = {mailbox_name_key(folder): folder for folder in folders.training_folders}
    if not generations.keys() <= names.keys():
        raise StaleMove("training_destinations_changed")
    names = {key: names[key] for key in generations}
    for key, folder in names.items():
        time_remaining(deadline)
        current = imap.folder_status(folder, ["UIDVALIDITY"])
        if uid_field(current, b"UIDVALIDITY", "uidvalidity_unavailable") != generations[key]:
            raise StaleMove("training_generation_changed")
    return names


def _imap_item(item, training_names):
    """Use the current server spelling for the selected destination."""
    destination = training_names.get(item["destination"])
    if destination is None:
        raise StaleMove("disallowed_destination")
    return item | {"destination": destination}


def apply_operation(registry, operation, *, allow_automatic=False):
    """Validate the entire batch before durably claiming and sending any item."""
    store = MoveStore(registry)
    work = store.load_for_execution(operation)
    if work is None:
        return
    owner, account, binding, expiry, revision, training, selection, items = work
    automatic = False
    filing = False
    evidence = {}
    generations = publication = None
    deadline = time.monotonic() + APPLY_SECONDS
    current = items[0]
    service = AccountConfigurationService(registry)

    def verify_revision(db):
        """Check effective settings without decrypting at each write boundary."""
        latest = service.resolve(owner, account, db, require_imported=True)
        if automatic and (
            not allow_automatic or not latest.automatic_live_moves_possible or latest.live_binding != binding
        ):
            raise StaleMove("automatic_moves_disabled")
        if latest.effective_dry_run:
            raise StaleMove("dry_run_enabled")
        if latest.revision != revision:
            raise StaleMove("configuration_changed")
        if mailbox_binding(latest.values) != binding:
            raise StaleMove("mailbox_binding_changed")
        if filing:
            return
        from .automatic_model import verify_publication

        scope = verify_publication(db, registry, owner, account, revision, publication)
        if scope.binding != binding or scope.generations != generations:
            raise StaleMove("model_changed")

    def verify_item(db, item):
        """Check that the versioned confirmation still names the same indexed copy."""
        if evidence and not verify_source_evidence(db, owner, account, binding, item, evidence[item["proposal_id"]]):
            raise StaleMove("source_evidence_changed")

    def verify_current(*selected):
        """Check settings, publication and selected evidence in one read snapshot."""
        nonlocal current
        with registry._connect(read_only=True) as db:
            db.execute("BEGIN")
            verify_revision(db)
            for current in selected:
                verify_item(db, current)

    def verify_claim(db):
        """Recheck the current item and revision in the claim transaction."""
        verify_revision(db)
        verify_item(db, current)

    def destination_names(folders, imap):
        """Resolve current filing leaves or revalidate all publication generations."""
        if filing:
            return {mailbox_name_key(folder): folder for folder in folders.move_targets}
        return verify_training_folders(imap, folders, generations, deadline)

    try:
        metadata = json.loads(training) if training is not None else None
        confirmed = json.loads(selection)
        if not isinstance(metadata, dict):
            raise StaleMove("model_incompatible")
        automatic = metadata.get("automatic", True)
        if isinstance(confirmed, dict):
            action = confirmed.get("action")
            if automatic or confirmed.get("version") != CONFIRMATION_VERSION or action not in (FILE, APPROVE_SUGGESTIONS):
                raise StaleMove("invalid_confirmation")
            filing = action == FILE
            for ref, item in zip(confirmed["ids"], items, strict=True):
                source = metadata["sources"].get(ref)
                if source is None or source[:3] != [item["source_folder"], item["uidvalidity"], item["uid"]]:
                    raise StaleMove("source_evidence_changed")
                if filing:
                    destination = confirmed.get("destination")
                    if (item["destination"] != destination
                            or metadata["filing"].get(destination) != item["destination_uidvalidity"]):
                        raise StaleMove("invalid_confirmation")
                elif ref != item["proposal_id"]:
                    raise StaleMove("invalid_confirmation")
                evidence[item["proposal_id"]] = source[3:]
        if not filing:
            generations, publication = metadata["generations"], metadata["publication"]
            if not isinstance(publication, str):
                raise StaleMove("model_incompatible")
        if time.time() >= expiry:
            raise StaleMove("preview_unavailable")
        with service.write_lock(owner, account), service.operation_lock("mailbox", binding):
            verify_current(*items)
            current = items[0]
            config, _ = service.network_config(
                owner, account, expected_revision=revision, require_writable=True,
            )
            if mailbox_binding(config) != binding:
                raise StaleMove("mailbox_binding_changed")
            store.learn_mailbox_binding(config)

            with account_connection(config, deadline) as imap:
                capabilities = imap.capabilities()
                if b"MOVE" not in capabilities or (automatic and b"UIDPLUS" not in capabilities):
                    _reject(store, operation, current, "native_move_required", "unsupported")
                    return

                folders = discover_folders(imap, config, deadline)
                names = destination_names(folders, imap)
                for current in items:
                    _validate_item(imap, folders, _imap_item(current, names), deadline,
                                   readonly=True, allow_read=bool(evidence))

                for current in items:
                    verify_current()
                    folders = discover_folders(imap, config, deadline)
                    item = _imap_item(current, destination_names(folders, imap))
                    source_flags, id_section = _validate_item(
                        imap, folders, item, deadline, readonly=False, allow_read=bool(evidence),
                    )
                    time_remaining(deadline)
                    if not store.claim(operation, current, check_revision=verify_claim, message_id_section=id_section):
                        raise StaleMove("dispatch_unavailable")
                    try:
                        destination_uid = _move_with_evidence(imap, item)
                    except Exception:
                        destination_uid = None
                    if destination_uid is None:
                        store.record(operation, current, "outcome_unknown", "acknowledgment_unavailable")
                        return
                    if not store.record(operation, current, "acknowledged", destination_uid=destination_uid):
                        return
                    failure = _verify_destination_flags(imap, item, destination_uid, source_flags, deadline)
                    if failure:
                        store.record(operation, current, "flags_unverified", failure, destination_uid)
                        return
                    store.record(operation, current, "applied", destination_uid=destination_uid)
    except StaleMove as exc:
        _reject(store, operation, current, str(exc))
    except (ConfigurationError, PreviewError) as exc:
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
