"""Resolve, revise, and protect the IMAP settings of a registered account."""

import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
import stat
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from .account_mailbox import mailbox_binding, read_legacy
from .folders import configured_folder_from_entry
from .move_store import learn_ipv6_dispatch_aliases
from .preview_runner import PreviewError
from .settings import configured_dry_run

FOLDER_FIELDS = ("source_folders", "destination_folders", "ignore_folders")
PUBLIC_FIELDS = ("host", "username", *FOLDER_FIELDS, "dry_run")
PROPOSED_FIELDS = frozenset((*PUBLIC_FIELDS, "password"))
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


class ConfigurationError(Exception):
    """Report a safe configuration error without exposing settings or credentials."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def migrate_imap_configuration(db):
    """Add managed settings and bind future previews to an effective revision."""
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 4:
        return
    if version not in (1, 2, 3):
        raise ValueError("This account registry uses an unsupported schema version.")
    if version == 1:
        db.execute("""CREATE TABLE account_imap_configuration (
            account_id TEXT PRIMARY KEY NOT NULL REFERENCES accounts(id),
            version INTEGER NOT NULL,
            settings TEXT,
            sealed_credential BLOB
        )""")
        db.execute("""CREATE TABLE legacy_imap_bindings (
            account_id TEXT PRIMARY KEY NOT NULL REFERENCES accounts(id),
            host TEXT NOT NULL,
            username TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE imap_revision_key (
            id INTEGER PRIMARY KEY CHECK(id = 1),
            secret BLOB NOT NULL
        )""")
        db.execute("INSERT INTO imap_revision_key VALUES (1, ?)", (os.urandom(32),))
        db.execute("ALTER TABLE sorting_previews ADD COLUMN configuration_revision TEXT")
    if version < 3:
        db.execute("""CREATE TABLE sorting_binding_aliases (
            historical_binding TEXT PRIMARY KEY NOT NULL,
            canonical_binding TEXT NOT NULL
        )""")
        db.execute("CREATE INDEX sorting_binding_aliases_by_canonical ON sorting_binding_aliases(canonical_binding)")
        db.execute("CREATE INDEX sorting_dispatches_by_operation ON sorting_dispatches(operation_id)")
    db.execute("CREATE TABLE sorting_binding_checks (binding TEXT PRIMARY KEY NOT NULL)")
    registrations = db.execute(
        """SELECT a.id, a.config_path, c.settings FROM accounts a
           LEFT JOIN account_imap_configuration c ON c.account_id = a.id"""
    ).fetchall()
    identities = []
    for account, path, managed in registrations:
        if managed is not None:
            identities.append(json.loads(managed))
        try:
            legacy, _ = read_legacy(Path(path))
            values = _settings(_legacy_values(legacy))
        except (PreviewError, ConfigurationError):
            # Keep the registration and history. Later requests cannot trust a
            # credential when its identity was unavailable during the upgrade.
            continue
        identity = values["host"], values["username"]
        if version == 1:
            db.execute("INSERT INTO legacy_imap_bindings VALUES (?, ?, ?)", (account, *identity))
        if _bound_legacy_identity(db, account) == identity:
            db.execute("INSERT OR IGNORE INTO sorting_binding_aliases VALUES (?, ?)",
                       (mailbox_binding(legacy), mailbox_binding(values)))
        identities.append(values)
    for values in identities:
        learn_ipv6_dispatch_aliases(db, values)
    db.execute("PRAGMA user_version = 4")


def _invalid(message="Enter valid IMAP settings."):
    return ConfigurationError(422, "configuration_invalid", message)


def _credential_error():
    return ConfigurationError(503, "credential_unavailable", "The IMAP credential provider is unavailable.")


def _credential_required():
    return ConfigurationError(422, "credential_required", "Enter a new password for this IMAP login.")


def _clean_text(value, size, label):
    if (not isinstance(value, str) or not value.strip() or len(value) > size
            or any(control in value for control in "\r\n\0")):
        raise _invalid(f"Enter a valid {label}.")
    return value


def normalize_host(value):
    """Accept an exact hostname or IP literal and no URL, port, or wildcard."""
    value = _clean_text(value, 253, "hostname").lower().removesuffix(".")
    try:
        return ipaddress.ip_address(value).compressed
    except ValueError:
        if not value.isascii() or not all(_HOST_LABEL.fullmatch(label) for label in value.split(".")):
            raise _invalid("Enter a hostname or IP address without a port or scheme.") from None
        return value


def _bound_legacy_identity(db, account):
    return db.execute(
        "SELECT host, username FROM legacy_imap_bindings WHERE account_id = ?", (account,),
    ).fetchone()


def _allowed_host(host):
    """Deny unlisted hosts before credential access, DNS, or opening a socket."""
    raw = os.environ.get("ISH_ALLOWED_IMAP_HOSTS", "")
    try:
        hosts = {normalize_host(value.strip()) for value in raw.split(",") if value.strip()}
    except ConfigurationError:
        raise ConfigurationError(503, "host_policy_invalid", "The server's IMAP destination policy is invalid.") from None
    if host not in hosts:
        raise ConfigurationError(422, "host_not_allowed", "This IMAP host is not allowed by the server.")


def _folder_entries(value, *, submitted):
    if not isinstance(value, list):
        raise _invalid("Folder selections must be lists.")
    if submitted and len(value) > 64:
        raise _invalid("Submit up to 64 entries per folder selection.")
    entries = []
    for entry in value:
        if isinstance(entry, str):
            entries.append(_clean_text(entry, 500, "folder name"))
        elif isinstance(entry, dict) and set(entry) <= {"name", "include_subfolders"}:
            name = _clean_text(entry.get("name"), 500, "folder name")
            recursive = entry.get("include_subfolders", False)
            if type(recursive) is not bool:
                raise _invalid("Folder recursion must be true or false.")
            entries.append({"name": name, "include_subfolders": recursive})
        else:
            raise _invalid("Folder selections require a name and a boolean recursion option.")
    return entries


def _settings(values, *, submitted=()):
    """Validate managed fields with the same representation used by the sorter."""
    host = normalize_host(values["host"])
    username = _clean_text(values["username"], 320, "username")
    try:
        dry_run = configured_dry_run(values)
    except ValueError:
        raise _invalid("Dry-run must be true or false.") from None
    return {
        "host": host, "username": username, "dry_run": dry_run,
        **{key: _folder_entries(values.get(key, []), submitted=key in submitted) for key in FOLDER_FIELDS},
    }


def _legacy_values(legacy):
    """Preserve existing recursion syntax without weakening managed-input validation."""
    values = dict(legacy)
    try:
        for key in FOLDER_FIELDS:
            entries = []
            for entry in legacy.get(key, []):
                selected = configured_folder_from_entry(entry)
                entries.append(entry if isinstance(entry, str) else {
                    "name": selected.name, "include_subfolders": selected.include_subfolders,
                })
            values[key] = entries
    except (TypeError, ValueError):
        raise _invalid("The registered legacy folder selections are invalid.") from None
    return values


class CredentialProvider:
    """Encrypt credentials to their account and identity using an operator key file."""

    @staticmethod
    def _fernet():
        path = os.environ.get("ISH_IMAP_KEY_FILE")
        if not path:
            raise _credential_error()
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o600):
                    raise ValueError
                token = file.read(128).strip()
            return Fernet(token)
        except (OSError, ValueError):
            raise _credential_error() from None

    def seal(self, account, identity, password):
        """Seal a supplied password without copying an existing legacy secret."""
        return self._fernet().encrypt(json.dumps([account, *identity, password]).encode())

    def open(self, account, identity, sealed):
        """Open an envelope only for the account and host/login it was saved for."""
        try:
            owner, host, user, password = json.loads(self._fernet().decrypt(sealed))
        except (InvalidToken, ValueError, TypeError):
            raise _credential_error() from None
        if owner != account or (host, user) != identity:
            raise _credential_error()
        return password


@dataclass(frozen=True)
class EffectiveConfiguration:
    """Separate public IMAP settings from legacy-only embedding inputs."""

    revision: str
    values: dict
    legacy: dict = field(repr=False)
    sealed_credential: bytes | None = field(repr=False)
    managed: bool
    legacy_credential_bound: bool

    @property
    def identity(self):
        return self.values["host"], self.values["username"]

    @property
    def effective_dry_run(self):
        return self.values["dry_run"] or "ISH_DRY_RUN" in os.environ

    def public(self):
        """Return the sole sanitized IMAP settings representation."""
        configured = (self.sealed_credential is not None if self.managed else
                      self.legacy_credential_bound and bool(self.legacy.get("password")))
        return {
            **self.values, "revision": self.revision, "mode": "managed" if self.managed else "legacy",
            "credential_configured": configured, "effective_dry_run": self.effective_dry_run,
        }


class AccountConfigurationService:
    """Apply owner scope, revisioning, and credential policy at all API entry points."""

    def __init__(self, registry):
        self.registry = registry
        self.credentials = CredentialProvider()

    @staticmethod
    def _registered(db, owner, account):
        row = db.execute(
            """SELECT a.config_path, COALESCE(c.version, 0), c.settings, c.sealed_credential
               FROM accounts a LEFT JOIN account_imap_configuration c ON c.account_id = a.id
               WHERE a.owner_id = ? AND a.id = ?""", (owner, account),
        ).fetchone()
        if row is None:
            raise ConfigurationError(404, "account_not_found", "Account not found.")
        return row

    def authorize(self, owner, account):
        """Check storage ownership without opening settings, keys, or network."""
        with self.registry._connect() as db:
            self._registered(db, owner, account)

    def _resolve(self, db, owner, account):
        path, version, settings, sealed = self._registered(db, owner, account)
        try:
            legacy, raw = read_legacy(Path(path))
        except PreviewError:
            raise _invalid("The registered legacy settings could not be read.") from None
        # The secret-backed revision covers the entire legacy snapshot, the
        # managed version (including rollback), and server dry-run precedence.
        secret = db.execute("SELECT secret FROM imap_revision_key WHERE id = 1").fetchone()[0]
        scope = json.dumps([account, version, "ISH_DRY_RUN" in os.environ]).encode()
        revision = hmac.new(secret, scope + b"\0" + raw, hashlib.sha256).hexdigest()
        values = _settings(json.loads(settings) if settings is not None else _legacy_values(legacy))
        managed = settings is not None
        bound = not managed and _bound_legacy_identity(db, account) == (values["host"], values["username"])
        return EffectiveConfiguration(revision, values, legacy, sealed, managed, bound)

    def resolve(self, owner, account, db=None):
        """Resolve the current snapshot without decrypting credentials."""
        if db is not None:
            return self._resolve(db, owner, account)
        with self.registry._connect() as connection:
            return self._resolve(connection, owner, account)

    @contextmanager
    def write_lock(self, owner, account):
        """Serialize account edits with apply across processes, even during IMAP I/O."""
        self.authorize(owner, account)
        suffix = hashlib.sha256(account.encode()).hexdigest()
        path = self.registry.path.with_name(f".{self.registry.path.name}.imap-{suffix}.lock")
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) != 0o600):
                    raise OSError
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ConfigurationError(409, "configuration_busy", "This account has an active configuration or move operation.") from None
                yield
        except OSError:
            raise ConfigurationError(503, "configuration_unavailable", "Could not lock this account's configuration.") from None

    def update(self, owner, account, revision, changes):
        """Apply one complete managed update or explicit legacy rollback atomically."""
        with self.write_lock(owner, account), self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = self.resolve(owner, account, db)
            if existing.revision != revision:
                raise ConfigurationError(409, "revision_conflict", "Settings changed. Reload them before saving.")
            if changes == {"use_legacy": True}:
                legacy = _settings(_legacy_values(existing.legacy))
                if (legacy["host"], legacy["username"]) != existing.identity:
                    raise ConfigurationError(409, "legacy_identity_changed", "Restore the legacy identity before rolling back.")
                if _bound_legacy_identity(db, account) != existing.identity:
                    raise _credential_required()
                settings = sealed = None
            else:
                if not changes or not set(changes) <= PROPOSED_FIELDS:
                    raise _invalid("Choose a supported IMAP setting to update.")
                values = existing.values | {key: changes[key] for key in PUBLIC_FIELDS if key in changes}
                if not existing.managed and "dry_run" not in changes:
                    values["dry_run"] = True
                values = _settings(values, submitted=changes)
                identity = values["host"], values["username"]
                _allowed_host(identity[0])
                if "password" in changes:
                    # Use a generic error for secrets without echoing their contents.
                    password = _clean_text(changes["password"], 4096, "password")
                    sealed = self.credentials.seal(account, identity, password)
                elif not existing.managed or identity != existing.identity:
                    raise _credential_required()
                else:
                    sealed = existing.sealed_credential
                settings = json.dumps(values)
            db.execute(
                """INSERT INTO account_imap_configuration VALUES (?, 1, ?, ?)
                   ON CONFLICT(account_id) DO UPDATE SET version = version + 1,
                   settings = excluded.settings, sealed_credential = excluded.sealed_credential""",
                (account, settings, sealed),
            )
            return self.resolve(owner, account, db).public()

    def network_config(self, owner, account, changes=None, *, expected_revision=None, require_writable=False):
        """Authorize network use and attach only the credential bound to that login."""
        existing = self.resolve(owner, account)
        if expected_revision is not None and existing.revision != expected_revision:
            raise ConfigurationError(409, "configuration_changed", "The account settings changed. Run a new preview.")
        changes = changes or {}
        if not set(changes) <= PROPOSED_FIELDS:
            raise _invalid("Choose valid IMAP settings to test.")
        values = _settings(
            existing.values | {key: changes[key] for key in PUBLIC_FIELDS if key in changes},
            submitted=changes,
        )
        identity = values["host"], values["username"]
        if require_writable and existing.effective_dry_run:
            raise ConfigurationError(422, "dry_run_enabled", "Dry-run mode blocks moves.")
        _allowed_host(identity[0])
        if "password" in changes:
            password = _clean_text(changes["password"], 4096, "password")
        elif identity != existing.identity:
            raise _credential_required()
        elif existing.managed:
            password = self.credentials.open(account, identity, existing.sealed_credential)
        else:
            if not existing.legacy_credential_bound:
                raise _credential_required()
            password = _clean_text(existing.legacy.get("password"), 4096, "password")
        # Only the preview pipeline uses these original non-IMAP settings.
        config = existing.legacy | values | {"password": password}
        return config, existing.revision
