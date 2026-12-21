"""Coordinate OpenAI capacity across workers using the same registry."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import math
import random
import re
import time
from uuid import uuid4

_TOKEN_RESERVE = 8192
_BATCH_TOKENS = 64_000
_LEASE_SECONDS = 120
_RESET_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|[dhms])")
_RESET_UNITS = {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}
_BUDGET = "openai-embeddings"


@dataclass(frozen=True)
class ProviderCall:
    """A verified credential fingerprint and a request callable."""

    credential: str
    send: Callable

    def __call__(self, profile, texts):
        return self.send(profile, texts)


@dataclass(frozen=True)
class ProviderResponse:
    """Validated response envelope with provider rate headers."""

    vectors: object
    headers: Mapping[str, str]


class ProviderRejected(Exception):
    """Report an explicit rejection with a safe code and parsed rate headers."""

    def __init__(self, code, headers):
        super().__init__(code)
        self.code = code
        self.headers = headers


def _seconds(value):
    """Accept only finite nonnegative durations."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _reset(value):
    """Read both numeric seconds and OpenAI's compound duration format."""
    seconds = _seconds(value)
    if seconds is not None:
        return seconds
    if not value:
        return None
    parts = _RESET_PART.findall(value)
    if "".join(number + unit for number, unit in parts) == value:
        return _seconds(sum(float(number) * _RESET_UNITS[unit] for number, unit in parts))
    return None


def _retry_after(headers, now):
    """Read Retry-After seconds or HTTP date and the millisecond variant."""
    delays = [0]
    milliseconds = _seconds(headers.get("retry-after-ms"))
    if milliseconds is not None:
        delays.append(milliseconds / 1000)
    value = headers.get("retry-after")
    seconds = _seconds(value)
    if value and seconds is None:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - now
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    if seconds is not None:
        delays.append(seconds)
    return max(delays)


def _install(db):
    """Initialize rate metadata without storing message or account data."""
    db.execute("""CREATE TABLE IF NOT EXISTS provider_embedding_budget (
                   bucket TEXT PRIMARY KEY, lease TEXT, expires REAL NOT NULL DEFAULT 0,
                   cooldown REAL NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0)""")
    db.execute("""CREATE TABLE IF NOT EXISTS provider_embedding_limits (
                   kind TEXT PRIMARY KEY, remaining INTEGER NOT NULL, resets REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS provider_embedding_stops (
                   credential TEXT PRIMARY KEY, reason TEXT NOT NULL)""")
    db.execute("INSERT OR IGNORE INTO provider_embedding_budget (bucket) VALUES (?)", (_BUDGET,))


def clear_stop(db, credential):
    """Allow an operator to resume after resolving a terminal provider error."""
    _install(db)
    db.execute("DELETE FROM provider_embedding_stops WHERE credential=?", (credential,))


def capacity(db, credential, *, fresh):
    """Return a token allowance and safe status under the writer transaction."""
    _install(db)
    stop = db.execute("SELECT reason FROM provider_embedding_stops WHERE credential=?",
                      (credential,)).fetchone()
    if stop:
        return 0, stop[0]
    now = time.time()
    expires, cooldown = db.execute(
        "SELECT expires, cooldown FROM provider_embedding_budget WHERE bucket=?", (_BUDGET,),
    ).fetchone()
    if max(expires, cooldown) > now:
        return 0, "embedding_rate_wait"
    limits = dict(db.execute("SELECT kind, remaining FROM provider_embedding_limits WHERE resets>?", (now,)))
    if limits.get("requests", 2) <= (0 if fresh else 1):
        return 0, "embedding_rate_wait"
    tokens = min(limits.get("tokens", _BATCH_TOKENS), limits.get("project-tokens", _BATCH_TOKENS))
    if not fresh and ("tokens" in limits or "project-tokens" in limits):
        tokens -= _TOKEN_RESERVE
        if tokens < _BATCH_TOKENS:
            tokens = max(0, tokens // 2)
    return min(tokens, _BATCH_TOKENS), None if tokens > 0 else "embedding_rate_wait"


def reserve(db, tokens):
    """Reserve one in-flight request and deduct known capacity before I/O."""
    lease = str(uuid4())
    now = time.time()
    db.execute("UPDATE provider_embedding_budget SET lease=?, expires=? WHERE bucket=?",
               (lease, now + _LEASE_SECONDS, _BUDGET))
    db.execute(
        """UPDATE provider_embedding_limits SET remaining=MAX(0, remaining -
           CASE WHEN kind='requests' THEN 1 ELSE ? END) WHERE resets>?""", (tokens, now),
    )
    return lease


def finish(db, lease, credential, headers, issue=None):
    """Update capacity without disturbing a newer lease."""
    now = time.time()
    row = db.execute("SELECT failures FROM provider_embedding_budget WHERE bucket=? AND lease=?",
                     (_BUDGET, lease)).fetchone()
    if row is None:
        return
    reset_wait = 0
    for kind in ("requests", "tokens", "project-tokens"):
        remaining = headers.get(f"x-ratelimit-remaining-{kind}")
        reset = _reset(headers.get(f"x-ratelimit-reset-{kind}"))
        if remaining is None or not re.fullmatch(r"[0-9]{1,15}", remaining):
            continue
        remaining = int(remaining)
        wait = reset if reset else 1
        db.execute("""INSERT INTO provider_embedding_limits VALUES (?, ?, ?)
                      ON CONFLICT(kind) DO UPDATE SET remaining=excluded.remaining, resets=excluded.resets""",
                   (kind, remaining, now + wait))
        if remaining == 0:
            reset_wait = max(reset_wait, wait)
    failures, = row
    if issue in {"embedding_quota_exhausted", "embedding_billing_required", "embedding_credential_rejected",
                 "embedding_provider_rejected"}:
        db.execute("INSERT OR REPLACE INTO provider_embedding_stops VALUES (?, ?)", (credential, issue))
    if issue in {"embedding_rate_wait", "embedding_request_uncertain"}:
        failures = min(failures + 1, 10)
        backoff = min(300, 2 ** failures)
        cooldown = now + max(random.uniform(backoff / 2, backoff), _retry_after(headers, now), reset_wait)
    else:
        failures, cooldown = 0, 0
    db.execute("""UPDATE provider_embedding_budget SET lease=NULL, expires=0, cooldown=?, failures=?
                  WHERE bucket=? AND lease=?""", (cooldown, failures, _BUDGET, lease))
