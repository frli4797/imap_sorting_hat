"""Resolve, revise, and protect the IMAP settings of a registered account."""

import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
import stat
from collections import Counter
from base64 import urlsafe_b64decode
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
IMPORT_RECEIPT_IDENTITY = ("yaml-import",)
PUBLIC_FIELDS = ("host", "username", *FOLDER_FIELDS, "dry_run")
PROPOSED_FIELDS = frozenset((*PUBLIC_FIELDS, "password"))
AUTOMATION_DEFAULTS = {
    "automatic_sorting": False, "automatic_live_moves": False, "poll_interval_seconds": 30,
}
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
    if version in (5, 6, 7, 8, 9, 10):
        return
    if version == 4:
        _migrate_imports(db)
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
    _migrate_imports(db)


def _migrate_imports(db):
    """Add registry-only sorter settings without importing anyone's configuration."""
    db.execute("""CREATE TABLE account_yaml_imports (
        account_id TEXT PRIMARY KEY NOT NULL REFERENCES accounts(id),
        sealed_source BLOB NOT NULL,
        sorter_settings TEXT NOT NULL,
        sealed_embedding_key BLOB NOT NULL
    )""")
    db.execute("PRAGMA user_version = 5")


def migrate_automatic_bindings(db):
    """Preserve valid exclusive live opt-ins and revoke ambiguous v6 permissions."""
    db.execute("ALTER TABLE account_automation ADD COLUMN live_binding TEXT")
    db.execute("CREATE UNIQUE INDEX account_automation_live_binding ON account_automation(live_binding)")
    bindings = {}
    for account, settings, credential in db.execute(
        """SELECT a.account_id, c.settings, c.sealed_credential FROM account_automation a
           LEFT JOIN account_imap_configuration c ON c.account_id = a.account_id
           WHERE a.live_moves = 1"""
    ):
        binding = None
        try:
            values = _settings(json.loads(settings))
            if credential is not None and not values["dry_run"]:
                binding = mailbox_binding(values)
        except (ConfigurationError, ValueError, TypeError, KeyError):
            pass
        bindings[account] = binding

    counts = Counter(bindings.values())
    for account, binding in bindings.items():
        if binding is not None and counts[binding] == 1:
            db.execute("UPDATE account_automation SET live_binding = ? WHERE account_id = ?", (binding, account))
        else:
            db.execute("UPDATE account_automation SET live_moves = 0 WHERE account_id = ?", (account,))
            db.execute("UPDATE account_imap_configuration SET version = version + 1 WHERE account_id = ?", (account,))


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

    def __init__(self, cipher=None):
        self._cipher = cipher

    @staticmethod
    def _load_operator_key():
        """Read a single protected key snapshot and validate its format."""
        path = os.environ.get("ISH_IMAP_KEY_FILE")
        if not path:
            raise _credential_error()
        try:
            key = _read_private_file(path, 128).strip()
            return key, Fernet(key)
        except (OSError, ValueError):
            raise _credential_error() from None

    @classmethod
    def _fernet(cls):
        return cls._load_operator_key()[1]

    @classmethod
    def for_embedding_rotation(cls, secret):
        """Keep validation and sealing on one key and reject its reuse as a provider credential."""
        key, cipher = cls._load_operator_key()
        cls.check_embedding_separation(key, secret)
        return cls(cipher)

    @staticmethod
    def check_embedding_separation(key, secret):
        """Reject use of the loaded registry key as an embedding credential."""
        candidate = secret.strip().encode()
        # Equivalent base64 encodings can represent the same registry key.
        candidate += b"=" * (-len(candidate) % 4)
        try:
            candidate_value = urlsafe_b64decode(candidate)
        except ValueError:
            candidate_value = b""
        if hmac.compare_digest(urlsafe_b64decode(key), candidate_value):
            raise _invalid("The embedding credential must differ from the registry encryption key.")

    def seal(self, account, identity, password):
        """Seal a supplied password without copying an existing legacy secret."""
        return (self._cipher or self._fernet()).encrypt(json.dumps([account, *identity, password]).encode())

    def open(self, account, identity, sealed):
        """Open an envelope only for the account and host/login it was saved for."""
        try:
            owner, *binding, password = json.loads((self._cipher or self._fernet()).decrypt(sealed))
        except (InvalidToken, ValueError, TypeError):
            raise _credential_error() from None
        if owner != account or tuple(binding) != identity or not isinstance(password, str):
            raise _credential_error()
        return password


@dataclass(frozen=True)
class EffectiveConfiguration:
    """Keep the effective revision separate from the saved version shared by imported account roles."""

    revision: str
    training_revision: str | None
    values: dict
    base_settings: dict = field(repr=False)
    sealed_credential: bytes | None = field(repr=False)
    managed: bool
    legacy_credential_bound: bool
    sealed_embedding_key: bytes | None = field(default=None, repr=False)

    live_binding: str | None = field(default=None, repr=False)
    automation: dict = field(default_factory=lambda: AUTOMATION_DEFAULTS.copy())

    @property
    def imported(self):
        return self.sealed_embedding_key is not None

    @property
    def identity(self):
        return self.values["host"], self.values["username"]

    @property
    def effective_dry_run(self):
        return self.values["dry_run"] or "ISH_DRY_RUN" in os.environ

    @property
    def automatic_live_moves_possible(self):
        """Check saved gates and ownership without assuming the daemon's environment."""
        return (self.automation["automatic_sorting"] and self.automation["automatic_live_moves"]
                and not self.values["dry_run"] and self.live_binding == mailbox_binding(self.values))

    def public(self):
        """Return the sole sanitized IMAP settings representation."""
        configured = (self.sealed_credential is not None if self.managed else
                      self.legacy_credential_bound and bool(self.base_settings.get("password")))
        return {
            **self.values, "revision": self.revision, "mode": "managed" if self.managed else "legacy",
            "credential_configured": configured, "effective_dry_run": self.effective_dry_run,
            "manual_effective_dry_run": self.effective_dry_run,
            **({"imported": True, **self.automation,
                "automatic_live_moves_possible": self.automatic_live_moves_possible} if self.imported else {}),
        }


def revision_environment():
    """Return the process settings that affect an indexed account revision."""
    return ("ISH_DRY_RUN" in os.environ, os.environ.get("ISH_CLASSIFICATION_PROBABILITY_THRESHOLD"),
            os.environ.get("ISH_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD"))


class AccountConfigurationService:
    """Apply owner scope, revisioning, and credential policy at all API entry points."""

    def __init__(self, registry):
        self.registry = registry
        self.credentials = CredentialProvider()

    @staticmethod
    def _registered(db, owner, account):
        row = db.execute(
            """SELECT a.config_path, COALESCE(c.version, 0), c.settings, c.sealed_credential,
                      i.sorter_settings, i.sealed_embedding_key
               FROM accounts a LEFT JOIN account_imap_configuration c ON c.account_id = a.id
               LEFT JOIN account_yaml_imports i ON i.account_id = a.id
               WHERE a.owner_id = ? AND a.id = ?""", (owner, account),
        ).fetchone()
        if row is None:
            raise ConfigurationError(404, "account_not_found", "Account not found.")
        return row

    def authorize(self, owner, account):
        """Check storage ownership without opening settings, keys, or network."""
        with self.registry._connect(read_only=True) as db:
            self._registered(db, owner, account)

    def _resolve(self, db, owner, account, *, require_imported=False):
        path, version, settings, sealed, sorter_settings, embedding = self._registered(db, owner, account)
        dry_run, *thresholds = revision_environment()
        scope = [account, version, dry_run]
        if sorter_settings is None:
            if require_imported:
                raise ConfigurationError(422, "import_required", "Import this account before running the worker.")
            try:
                base, raw = read_legacy(Path(path))
            except PreviewError:
                raise _invalid("The registered legacy settings could not be read.") from None
        else:
            if settings is None or sealed is None:
                raise _invalid("Imported account settings are incomplete.")
            base, raw = json.loads(sorter_settings), b""
            scope.extend(thresholds)
        secret = db.execute("SELECT secret FROM imap_revision_key WHERE id = 1").fetchone()[0]
        revision = hmac.new(secret, json.dumps(scope).encode() + b"\0" + raw, hashlib.sha256).hexdigest()
        values = _settings(json.loads(settings) if settings is not None else _legacy_values(base))
        managed = settings is not None
        bound = not managed and _bound_legacy_identity(db, account) == (values["host"], values["username"])
        automation = AUTOMATION_DEFAULTS.copy()
        live_binding = None
        if embedding is not None and db.execute("PRAGMA user_version").fetchone()[0] >= 7:
            row = db.execute(
                "SELECT enabled, live_moves, interval_seconds, live_binding FROM account_automation WHERE account_id = ?",
                (account,),
            ).fetchone()
            if row:
                enabled, live, interval, live_binding = row
                automation = {"automatic_sorting": bool(enabled), "automatic_live_moves": bool(live),
                              "poll_interval_seconds": interval}
        training_revision = f"saved:{account}:{version}" if sorter_settings is not None else None
        return EffectiveConfiguration(revision, training_revision, values, base, sealed, managed, bound,
                                      embedding, live_binding, automation)

    def resolve(self, owner, account, db=None, *, require_imported=False):
        """Resolve the current snapshot without decrypting credentials."""
        if db is not None:
            return self._resolve(db, owner, account, require_imported=require_imported)
        with self.registry._connect(read_only=True) as connection:
            connection.execute("BEGIN")
            return self._resolve(connection, owner, account, require_imported=require_imported)

    @contextmanager
    def write_lock(self, owner, account):
        """Serialize account edits with apply across processes, even during IMAP I/O."""
        self.authorize(owner, account)
        with self.operation_lock("imap", account):
            yield

    @contextmanager
    def operation_lock(self, kind, key):
        """Hold an OS lock in the shared registry directory until the worker exits."""
        suffix = hashlib.sha256(key.encode()).hexdigest()
        path = self.registry.path.with_name(f".{self.registry.path.name}.{kind}-{suffix}.lock")
        try:
            if self.registry.path.stat().st_nlink != 1:
                raise OSError
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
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
                if existing.imported:
                    raise ConfigurationError(409, "registry_only", "Imported accounts are managed by the registry.")
                legacy = _settings(_legacy_values(existing.base_settings))
                if (legacy["host"], legacy["username"]) != existing.identity:
                    raise ConfigurationError(409, "legacy_identity_changed", "Restore the legacy identity before rolling back.")
                if _bound_legacy_identity(db, account) != existing.identity:
                    raise _credential_required()
                settings = sealed = None
            else:
                automatic = {key: changes[key] for key in AUTOMATION_DEFAULTS if key in changes}
                changes = {key: value for key, value in changes.items() if key not in AUTOMATION_DEFAULTS}
                if (not changes and not automatic) or not set(changes) <= PROPOSED_FIELDS:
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
                self._save_automation(db, account, existing, automatic, values)
            if existing.imported:
                from .index_library import preserve_legacy_discovery

                preserve_legacy_discovery(db, self.registry, owner, account, existing, next_values=values)
            db.execute(
                """INSERT INTO account_imap_configuration VALUES (?, 1, ?, ?)
                   ON CONFLICT(account_id) DO UPDATE SET version = version + 1,
                   settings = excluded.settings, sealed_credential = excluded.sealed_credential""",
                (account, settings, sealed),
            )
            return self.resolve(owner, account, db).public()

    @staticmethod
    def _save_automation(db, account, existing, changes, imap_values):
        """Validate explicit activation and clear live permission on identity change or disable."""
        if changes and not existing.imported:
            raise ConfigurationError(422, "import_required", "Import this account before enabling automatic sorting.")
        if not existing.imported:
            return
        options = existing.automation | changes
        enabled = options["automatic_sorting"]
        live = options["automatic_live_moves"]
        interval = options["poll_interval_seconds"]
        if type(enabled) is not bool or type(live) is not bool or type(interval) is not int or not 30 <= interval <= 86400:
            raise _invalid("Choose a poll interval from 30 to 86400 seconds and valid automatic sorting options.")
        identity_changed = (imap_values["host"], imap_values["username"]) != existing.identity
        if changes.get("automatic_live_moves") is True and (identity_changed or not enabled or imap_values["dry_run"]):
            raise _invalid("Save the mailbox identity first. Enable automatic sorting and turn off dry-run before allowing automatic moves.")
        if identity_changed or not enabled or imap_values["dry_run"]:
            live = False
        options["automatic_live_moves"] = live
        binding = mailbox_binding(imap_values) if live else None
        if binding is not None and db.execute(
            "SELECT 1 FROM account_automation WHERE live_binding = ? AND account_id != ?", (binding, account),
        ).fetchone():
            raise ConfigurationError(409, "automatic_mailbox_conflict",
                                     "Automatic moves are already configured for this mailbox.")
        if options != existing.automation or binding != existing.live_binding or (identity_changed and enabled):
            db.execute(
                """INSERT INTO account_automation (account_id, enabled, live_moves, interval_seconds, live_binding)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT(account_id) DO UPDATE SET
                   enabled = excluded.enabled, live_moves = excluded.live_moves,
                   interval_seconds = excluded.interval_seconds, live_binding = excluded.live_binding, next_at = 0""",
                (account, enabled, live, interval, binding),
            )

    def rotate_embedding_key(self, owner, account, key_file):
        """Replace one imported account's embedding credential and advance its revision."""
        with self.write_lock(owner, account), self.registry._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = self.resolve(owner, account, db, require_imported=True)
            secret = _read_embedding_key(key_file)
            credentials = self.credentials.for_embedding_rotation(secret)
            receipt, = db.execute("SELECT sealed_source FROM account_yaml_imports WHERE account_id = ?",
                                  (account,)).fetchone()
            try:
                credentials.open(account, IMPORT_RECEIPT_IDENTITY, receipt)
            except ConfigurationError:
                raise ConfigurationError(
                    503, "credential_unavailable", "The operator key could not verify this account's import receipt.",
                ) from None
            model = existing.base_settings["openai_model"]
            sealed = credentials.seal(account, embedding_identity(model), secret)
            from .index_library import preserve_legacy_discovery

            preserve_legacy_discovery(db, self.registry, owner, account, existing)
            db.execute("UPDATE account_yaml_imports SET sealed_embedding_key = ? WHERE account_id = ?",
                       (sealed, account))
            db.execute("UPDATE account_imap_configuration SET version = version + 1 WHERE account_id = ?",
                       (account,))

    def network_config(
        self, owner, account, changes=None, *, expected_revision=None, require_writable=False,
        include_embeddings=False, require_imported=False,
    ):
        """Authorize network use and attach only the credential bound to that login."""
        existing = self.resolve(owner, account, require_imported=require_imported)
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
            password = _clean_text(existing.base_settings.get("password"), 4096, "password")
        config = existing.base_settings | values | {"password": password}
        if existing.imported and include_embeddings:
            config["openai_api_key"] = self.credentials.open(
                account, embedding_identity(config["openai_model"]), existing.sealed_embedding_key,
            )
        return config, existing.revision


def embedding_identity(model):
    """Bind the embedding envelope to the account, provider, and model."""
    return ("embedding", "openai", model)



def _read_private_file(path, limit):
    """Read bounded data from a nonsymlink private file owned by the operator."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o600):
            raise ValueError
        raw = file.read(limit + 1)
    if len(raw) > limit:
        raise ValueError
    return raw


def _read_embedding_key(path):
    """Read one credential followed by at most one line ending."""
    try:
        raw = _read_private_file(path, 4098)
        return _clean_text(raw.decode("utf-8").removesuffix("\n").removesuffix("\r"),
                           4096, "embedding credential")
    except (OSError, ValueError):
        raise _invalid("Supply a readable, operator-owned embedding key file with mode 0600.") from None
