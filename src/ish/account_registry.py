"""Store account ownership and credentials separately from the sorter."""

import hashlib
import os
import re
import secrets
import sqlite3
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import yaml

from .account_configuration import (
    ConfigurationError, migrate_automatic_bindings, migrate_imap_configuration, normalize_host,
)
from .embedding_upgrade import migrate_discovery, migrate_embeddings
from .move_store import migrate_move_registry

REGISTRY_APPLICATION_ID = 0x49534841  # ISHA
REGISTRY_SCHEMA_VERSION = 10
SESSION_SECONDS = 8 * 60 * 60
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


@dataclass(frozen=True)
class AccountSummary:
    """The account metadata visible to its authenticated owner."""

    id: str
    display_name: str


def _digest(token: str) -> bytes | None:
    """Hash a generated opaque token without retaining its plaintext."""
    if not _TOKEN.fullmatch(token):
        return None
    return hashlib.sha256(token.encode("ascii")).digest()


class AccountRegistry:
    """Resolve account IDs within an owner and manage opaque browser sessions."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()

    def _check_permissions(self) -> None:
        """Require a private regular file owned by the account API operator."""
        info = self.path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Choose a regular file for the account registry.")
        if info.st_uid != os.geteuid():
            raise ValueError("Run as the registry owner or transfer ownership to the API service user.")
        if stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("Account registry permissions must be private. Run chmod 600 on the registry file.")

    @contextmanager
    def _connect(self, *, read_only=False):
        """Open a private registry and close it after commit or rollback."""
        self._check_permissions()
        mode = "ro" if read_only else "rw"
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create a private registry file and initialize its schema once."""
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            try:
                os.fchmod(descriptor, 0o600)
            finally:
                os.close(descriptor)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            if application_id == REGISTRY_APPLICATION_ID:
                self._upgrade(db)
                return
            if application_id or db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                raise ValueError("The specified database is not an ish account registry.")

            db.execute("""CREATE TABLE owners (
                id TEXT PRIMARY KEY NOT NULL,
                token_digest BLOB UNIQUE
            )""")
            db.execute("""CREATE TABLE accounts (
                id TEXT PRIMARY KEY NOT NULL,
                owner_id TEXT NOT NULL REFERENCES owners(id),
                display_name TEXT NOT NULL,
                config_path TEXT NOT NULL UNIQUE
            )""")
            db.execute("CREATE INDEX accounts_by_owner ON accounts(owner_id, display_name, id)")
            db.execute("""CREATE TABLE sessions (
                token_digest BLOB PRIMARY KEY NOT NULL,
                owner_id TEXT NOT NULL REFERENCES owners(id),
                expires_at INTEGER NOT NULL
            )""")
            db.execute("CREATE INDEX sessions_by_owner ON sessions(owner_id)")
            db.execute("CREATE INDEX sessions_by_expiry ON sessions(expires_at)")
            db.execute(f"PRAGMA application_id = {REGISTRY_APPLICATION_ID}")
            self._upgrade(db)

    def check_schema(self) -> None:
        """Verify and upgrade an existing private registry at server startup."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA application_id").fetchone()[0] != REGISTRY_APPLICATION_ID:
                raise ValueError("The specified database is not an ish account registry.")
            self._upgrade(db)

    @staticmethod
    def _upgrade(db):
        """Upgrade settings and move history together in the caller's transaction."""
        migrate_move_registry(db)
        migrate_imap_configuration(db)
        if db.execute("PRAGMA user_version").fetchone()[0] == 5:
            db.execute("""CREATE TABLE account_automation (
                account_id TEXT PRIMARY KEY NOT NULL REFERENCES account_yaml_imports(account_id),
                enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
                live_moves INTEGER NOT NULL CHECK (live_moves IN (0, 1) AND live_moves <= enabled),
                interval_seconds INTEGER NOT NULL CHECK (interval_seconds BETWEEN 30 AND 86400),
                next_at REAL NOT NULL DEFAULT 0
            )""")
            db.execute("""CREATE TABLE automatic_previews (
                preview_id TEXT PRIMARY KEY NOT NULL REFERENCES sorting_previews(id) ON DELETE CASCADE,
                training_generations TEXT NOT NULL
            )""")
            db.execute("PRAGMA user_version = 6")
        if db.execute("PRAGMA user_version").fetchone()[0] == 6:
            migrate_automatic_bindings(db)
            db.execute("PRAGMA user_version = 7")
        if db.execute("PRAGMA user_version").fetchone()[0] == 7:
            migrate_embeddings(db)
            db.execute("PRAGMA user_version = 8")
        if db.execute("PRAGMA user_version").fetchone()[0] == 8:
            migrate_discovery(db)
            db.execute("PRAGMA user_version = 9")
        if db.execute("PRAGMA user_version").fetchone()[0] == 9:
            db.execute("ALTER TABLE sorting_dispatches ADD COLUMN message_id_fingerprint BLOB")
            db.execute(f"PRAGMA user_version = {REGISTRY_SCHEMA_VERSION}")

    def _validate_legacy_config(self, config: Path) -> tuple[Path, os.stat_result, tuple[str, str] | None]:
        """Check the legacy YAML account fields without loading sorter settings."""
        path = config.expanduser().resolve(strict=True)
        if path == self.path or (self.path.exists() and path.samefile(self.path)):
            raise ValueError("Choose the legacy settings file, not the account registry.")
        if not path.is_file():
            raise ValueError("Choose a regular legacy settings file.")
        try:
            with path.open(encoding="utf-8") as file:
                identity = os.fstat(file.fileno())
                settings = yaml.safe_load(file)
        except (UnicodeError, yaml.YAMLError):
            raise ValueError("Legacy settings must be valid UTF-8 YAML.") from None
        if not isinstance(settings, dict) or not all(
            isinstance(settings.get(key), str) and settings[key].strip()
            for key in ("host", "username")
        ):
            raise ValueError("Legacy settings must be a YAML mapping with a nonempty host and username.")
        try:
            login = normalize_host(settings["host"]), settings["username"]
        except ConfigurationError:
            login = None
        return path, identity, login

    def bootstrap(self, owner: str, display_name: str, config: Path) -> AccountSummary:
        """Validate legacy settings and atomically register their canonical path."""
        owner, display_name = owner.strip(), display_name.strip()
        if not owner or not display_name:
            raise ValueError("Owner and display name must be nonempty.")
        config_path, validated, login = self._validate_legacy_config(config)
        self.initialize()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = config_path.stat()
            if not os.path.samestat(validated, current):
                raise ValueError("The legacy settings file was replaced during validation. Retry bootstrap.")
            if current.st_nlink != 1:
                raise ValueError("Legacy settings must have a single hard link before registration.")
            db.execute("INSERT INTO owners(id) VALUES (?) ON CONFLICT(id) DO NOTHING", (owner,))
            row = db.execute(
                """INSERT INTO accounts(id, owner_id, display_name, config_path)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(config_path) DO UPDATE SET display_name = excluded.display_name
                   WHERE accounts.owner_id = excluded.owner_id
                   RETURNING id, display_name""",
                (str(uuid4()), owner, display_name, str(config_path)),
            ).fetchone()
            if row is None:
                raise ValueError("That settings file is already registered to another owner.")
            if login is not None:
                # A repeat bootstrap can rename the display label, never rebind a saved login.
                db.execute(
                    "INSERT INTO legacy_imap_bindings VALUES (?, ?, ?) ON CONFLICT(account_id) DO NOTHING",
                    (row[0], *login),
                )
        return AccountSummary(*row)

    def issue_token(self, owner: str) -> str:
        """Rotate an owner's credential and invalidate their browser sessions."""
        owner = owner.strip()
        if not owner:
            raise ValueError("Owner must be nonempty.")
        token = secrets.token_urlsafe(32)
        with self._connect() as db:
            db.execute(
                """INSERT INTO owners(id, token_digest) VALUES (?, ?)
                   ON CONFLICT(id) DO UPDATE SET token_digest = excluded.token_digest""",
                (owner, _digest(token)),
            )
            db.execute("DELETE FROM sessions WHERE owner_id = ?", (owner,))
        return token

    def owner_for_token(self, token: str) -> str | None:
        """Resolve a bearer credential to its owner."""
        digest = _digest(token)
        if digest is None:
            return None
        with self._connect() as db:
            row = db.execute("SELECT id FROM owners WHERE token_digest = ?", (digest,)).fetchone()
        return row[0] if row else None

    def start_session(self, token: str) -> str | None:
        """Exchange a valid bearer credential for an expiring server-side session."""
        digest = _digest(token)
        if digest is None:
            return None
        now = int(time.time())
        session = secrets.token_urlsafe(32)
        with self._connect() as db:
            row = db.execute(
                """INSERT INTO sessions(token_digest, owner_id, expires_at)
                   SELECT ?, id, ? FROM owners WHERE token_digest = ?
                   RETURNING owner_id""",
                (_digest(session), now + SESSION_SECONDS, digest),
            ).fetchone()
            if row:
                db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        return session if row else None

    def owner_for_session(self, token: str) -> str | None:
        """Resolve a browser session only while the registry considers it active."""
        digest = _digest(token)
        if digest is None:
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT owner_id FROM sessions WHERE token_digest = ? AND expires_at > ?",
                (digest, int(time.time())),
            ).fetchone()
        return row[0] if row else None

    def end_session(self, token: str) -> None:
        """Invalidate the browser session at the server."""
        digest = _digest(token)
        if digest is not None:
            with self._connect() as db:
                db.execute("DELETE FROM sessions WHERE token_digest = ?", (digest,))

    def list_accounts(self, owner: str) -> list[AccountSummary]:
        """List only accounts belonging to the authenticated owner."""
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, display_name FROM accounts
                   WHERE owner_id = ? ORDER BY display_name, id""",
                (owner,),
            ).fetchall()
        return [AccountSummary(*row) for row in rows]

    def get_account(self, owner: str, account_id: str) -> AccountSummary | None:
        """Select an account only if its ID and owner match."""
        with self._connect() as db:
            row = db.execute(
                "SELECT id, display_name FROM accounts WHERE owner_id = ? AND id = ?",
                (owner, account_id),
            ).fetchone()
        return AccountSummary(*row) if row else None
