"""Explicit, offline import of an operator-owned sorter configuration."""

import hashlib
import hmac
import json
import os
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from .account_configuration import (
    IMPORT_RECEIPT_IDENTITY, AccountConfigurationService, ConfigurationError, CredentialProvider,
    _allowed_host, _bound_legacy_identity,
    _clean_text, _invalid, _legacy_values, _settings, embedding_identity,
)
from .account_mailbox import read_legacy
from .account_registry import REGISTRY_APPLICATION_ID, REGISTRY_SCHEMA_VERSION
from .preview_runner import PreviewError
from .settings import resolve_classification_thresholds


def _conflict(message):
    return ConfigurationError(409, "import_conflict", message)


def _read_source(path, registry):
    """Validate an explicit source path before opening the registry for writes."""
    if path == registry.path:
        raise _invalid("Choose a settings YAML file separate from the registry.")
    try:
        # Keep the original absolute path so the safe reader can detect aliases.
        return read_legacy(path, for_import=True)
    except PreviewError:
        raise _invalid("Could not read a safe, operator-owned settings YAML file.") from None


def _inspect(db, path, owner, values, keep_managed):
    """Check ownership and receipts without opening credentials or changing rows."""
    if db.execute("PRAGMA application_id").fetchone()[0] != REGISTRY_APPLICATION_ID:
        raise _invalid("Choose an ish account registry.")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if not 0 <= version <= REGISTRY_SCHEMA_VERSION:
        raise _invalid("This account registry uses an unsupported schema version.")
    row = db.execute("SELECT id, owner_id FROM accounts WHERE config_path = ?", (str(path),)).fetchone()
    if row is None:
        return None, owner, None, None
    account, registered_owner = row
    if owner is not None and registered_owner != owner:
        raise _conflict("That settings file is already registered to another owner.")
    if version >= 5:
        receipt = db.execute("SELECT sealed_source FROM account_yaml_imports WHERE account_id = ?", (account,)).fetchone()
        if receipt is not None:
            return account, registered_owner, None, receipt[0]
    if version >= 2:
        managed = db.execute(
            "SELECT settings, sealed_credential FROM account_imap_configuration WHERE account_id = ?", (account,),
        ).fetchone()
        if managed is not None and managed[0] is not None:
            if managed[1] is None:
                raise _conflict("Save a verified IMAP credential before importing this account.")
            settings = _settings(json.loads(managed[0]))
            if (settings["host"], settings["username"]) != (values["host"], values["username"]) and not keep_managed:
                raise _conflict("Managed IMAP identity differs from YAML. Explicitly select --keep-managed-imap to retain it.")
            return account, registered_owner, (settings, managed[1]), None
    binding = _bound_legacy_identity(db, account) if version >= 2 else None
    if binding is None:
        raise _conflict("This legacy IMAP identity is unverified. Verify the account before importing its password.")
    if binding != (values["host"], values["username"]):
        raise _conflict("Restore the verified legacy host and login before importing its password.")
    return account, registered_owner, None, None


def _check_receipt(credentials, account, receipt, source_digest):
    """Confirm an unchanged source using an encrypted, account-bound receipt."""
    previous = credentials.open(account, IMPORT_RECEIPT_IDENTITY, receipt)
    if not hmac.compare_digest(previous, source_digest):
        raise _conflict("The imported source changed. Edit the existing account through its managed settings.")
    return {"account_id": account, "status": "already_imported"}


def import_yaml(registry, owner, display_name, source, *, dry_run=False, keep_managed=False):
    """Plan or atomically import one file, preserving any existing account ID."""
    if owner is not None:
        owner = _clean_text(owner.strip(), 320, "owner")
    if display_name is not None:
        display_name = _clean_text(display_name.strip(), 320, "display name")
    try:
        path = Path(os.path.abspath(source.expanduser()))
    except RuntimeError:
        raise _invalid("Choose a settings YAML file.") from None
    legacy, raw = _read_source(path, registry)
    values = _settings(_legacy_values(legacy))
    service = AccountConfigurationService(registry)
    source_digest = hashlib.sha256(raw).hexdigest()
    if registry.path.exists():
        with registry._connect(read_only=True) as db:
            account, owner, managed, receipt = _inspect(db, path, owner, values, keep_managed)
    else:
        account, managed, receipt = None, None, None
    if receipt is not None:
        return _check_receipt(service.credentials, account, receipt, source_digest)
    if account is None and (owner is None or display_name is None):
        raise _invalid("Supply --owner and --display-name when importing an unregistered settings file.")
    imap = managed[0] if managed else dict(values, dry_run=True)
    if not imap["source_folders"] or not imap["destination_folders"]:
        raise _invalid("Select at least one source and destination folder before importing.")
    _allowed_host(imap["host"])
    password = None if managed else _clean_text(legacy.get("password"), 4096, "IMAP password")
    embedding_key = _clean_text(legacy.get("openai_api_key"), 4096, "embedding credential")
    model = _clean_text(legacy.get("openai_model", "text-embedding-ada-002"), 320, "embedding model")
    thresholds, _ = resolve_classification_thresholds(legacy, {})
    try:
        scores = {key: float(value) for key, value in thresholds.items()}
    except (TypeError, ValueError, OverflowError):
        raise _invalid("Classification thresholds must be numbers between zero and one.") from None
    if any(not 0 <= score <= 1 for score in scores.values()):
        raise _invalid("Classification thresholds must be numbers between zero and one.")
    credentials = CredentialProvider(service.credentials._fernet())
    if managed:
        credentials.open(account, (managed[0]["host"], managed[0]["username"]), managed[1])
    if dry_run:
        return {"account_id": account, "status": "would_import", "retains_managed_imap": managed is not None,
                "dry_run": imap["dry_run"], "automatic_sorting": False}

    registry.initialize()
    lock = service.write_lock(owner, account) if account is not None else nullcontext()
    with lock, registry._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        _, current = _read_source(path, registry)
        if current != raw:
            raise _conflict("The settings file changed during import. Retry with a fresh plan.")
        checked_account, _, checked_managed, receipt = _inspect(db, path, owner, values, keep_managed)
        if receipt is not None:
            return _check_receipt(credentials, checked_account, receipt, source_digest)
        if (checked_account, checked_managed) != (account, managed):
            raise _conflict("The account changed during import. Retry with a fresh plan.")
        if account is None:
            account = str(uuid4())
            db.execute("INSERT INTO owners(id) VALUES (?) ON CONFLICT(id) DO NOTHING", (owner,))
            db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?)", (account, owner, display_name, str(path)))
        sealed = (managed[1] if managed else
                  credentials.seal(account, (imap["host"], imap["username"]), password))
        sealed_key = credentials.seal(account, embedding_identity(model), embedding_key)
        db.execute(
            """INSERT INTO account_imap_configuration VALUES (?, 1, ?, ?)
               ON CONFLICT(account_id) DO UPDATE SET version = version + 1,
               settings = excluded.settings, sealed_credential = excluded.sealed_credential""",
            (account, json.dumps(imap), sealed),
        )
        db.execute("INSERT INTO account_yaml_imports VALUES (?, ?, ?, ?)", (
            account, credentials.seal(account, IMPORT_RECEIPT_IDENTITY, source_digest),
            json.dumps({"openai_model": model, **scores}), sealed_key,
        ))
    return {"account_id": account, "status": "imported", "dry_run": imap["dry_run"], "automatic_sorting": False}
