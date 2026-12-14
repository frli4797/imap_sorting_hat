"""Store account ownership and credentials separately from the sorter."""

import hashlib
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

REGISTRY_APPLICATION_ID = 0x49534841  # ISHA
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

    @contextmanager
    def _connect(self):
        """Open an existing database and close it after commit or rollback."""
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create a private registry file and initialize its schema once."""
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDONLY, 0o600)
        os.close(descriptor)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            if application_id == REGISTRY_APPLICATION_ID:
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

    def check_schema(self) -> None:
        """Verify that the server was pointed at an initialized registry."""
        with self._connect() as db:
            if db.execute("PRAGMA application_id").fetchone()[0] != REGISTRY_APPLICATION_ID:
                raise ValueError("The specified database is not an ish account registry.")

    def bootstrap(self, owner: str, display_name: str, config: Path) -> AccountSummary:
        """Register a legacy settings path without loading its contents."""
        owner, display_name = owner.strip(), display_name.strip()
        if not owner or not display_name:
            raise ValueError("Owner and display name must be nonempty.")
        config_path = config.expanduser().resolve(strict=True)
        if not config_path.is_file():
            raise ValueError("Choose a legacy settings file.")
        with self._connect() as db:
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
