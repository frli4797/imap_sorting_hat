"""Shared account-backed IMAP discovery and verified mailbox metadata."""

import hashlib
import json
import os
import stat
import ssl
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from imaplib import IMAP4
from pathlib import Path
from time import monotonic

import imapclient
import yaml

from .folders import ImapFolder, ResolvedFolders, folder_from_list_response, resolve_folders
from .preview_runner import PreviewError

MAX_LISTED_FOLDERS = 1000
MAX_SETTINGS_BYTES = 64 * 1024


def time_remaining(deadline: float) -> float:
    """Return the remaining budget for the next operation."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise PreviewError("deadline_exceeded")
    return remaining


def read_legacy(path: Path, *, for_import=False) -> tuple[dict, bytes]:
    """Read the registered settings file without initializing legacy state."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            identity = os.fstat(file.fileno())
            if (
                not stat.S_ISREG(identity.st_mode) or identity.st_nlink != 1
                or path != path.resolve(strict=True)
                or not os.path.samestat(identity, path.stat())
            ):
                raise ValueError
            if for_import and (identity.st_uid != os.geteuid() or identity.st_mode & 0o022):
                raise ValueError
            raw = file.read(MAX_SETTINGS_BYTES + 1)
        if len(raw) > MAX_SETTINGS_BYTES:
            raise ValueError
        config = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(config, dict) or not all(
            isinstance(config.get(field), str) and config[field].strip()
            for field in ("host", "username")
        ):
            raise ValueError
        for key in ("source_folders", "destination_folders", "ignore_folders"):
            if not isinstance(config.get(key, []), list):
                raise ValueError
    except Exception:
        raise PreviewError("configuration_invalid") from None
    return config, raw


@dataclass(frozen=True)
class AccountFolders(ResolvedFolders):
    """The resolved hierarchy and the listing that produced it."""

    available_folders: list[ImapFolder]


def discover_folders(imap, config: dict, deadline: float):
    """Resolve scan folders and training destinations from this pass's LIST."""
    time_remaining(deadline)
    try:
        listing = imap.list_folders()
        if not listing or len(listing) > MAX_LISTED_FOLDERS:
            raise ValueError
        available = [folder_from_list_response(entry) for entry in listing]
    except Exception:
        raise PreviewError("discovery_failed") from None
    try:
        resolved = resolve_folders(
            config.get("source_folders", []), config.get("destination_folders", []),
            config.get("ignore_folders", []), available,
        )
        return AccountFolders(
            resolved.scan_folders, resolved.training_folders, resolved.move_targets,
            resolved.ignored_folders, available,
        )
    except (TypeError, ValueError):
        raise PreviewError("configuration_invalid") from None


def search_uids(imap, first, last, deadline, *, unread):
    """Search one bounded UID range without fetching message content."""
    if first > last:
        return []
    criteria = ["UID", f"{first}:{last}"]
    if unread:
        criteria.append("UNSEEN")
    if unread:
        criteria.append("UNDELETED")
    time_remaining(deadline)
    return sorted({uid for uid in imap.search(criteria) if first <= uid <= last}, reverse=True)


def uid_field(metadata: dict, key: bytes, code: str) -> int:
    """Read a positive IMAP UID metadata value without guessing mailbox identity."""
    value = metadata.get(key) if isinstance(metadata, dict) else None
    if type(value) is not int or not 1 <= value < 2 ** 32:
        raise PreviewError(code)
    return value


def mailbox_binding(config: dict) -> str:
    """Identify the authenticated hostname and login without storing credentials."""
    identity = [config["host"].rstrip(".").lower(), config["username"]]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def account_connection(config: dict, deadline: float):
    """Authenticate a TLS UID session with no automatic reconnect or retry."""
    imap = None
    try:
        try:
            imap = imapclient.IMAPClient(
                config["host"], port=993, ssl=True, ssl_context=ssl.create_default_context(),
                use_uid=True, timeout=time_remaining(deadline),
            )
            imap.login(config["username"], config.get("password", ""))
        except PreviewError:
            raise
        except Exception:
            raise PreviewError("mailbox_read_failed") from None
        yield imap
    finally:
        if imap is not None:
            with suppress(OSError, IMAP4.error, imapclient.exceptions.IMAPClientError):
                imap.shutdown()
