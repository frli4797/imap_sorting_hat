"""Persist bounded source scan progress independently of training."""

import hashlib
import json
import os
import stat
from bisect import bisect_right

from .account_mailbox import mailbox_binding, search_uids, time_remaining
from .preview_runner import PreviewError

UID_WINDOW = 1000
MAX_STATE_BYTES = 1024 * 1024
MAX_PENDING_UIDS = 40
MAX_RETRY_UIDS = 8


class AutomaticState:
    """Keep scan progress private to an owner, account, binding and mode."""

    def __init__(self, registry, owner, account, config, *, dry_run):
        """Read the scan cursor without loading any legacy pickle data."""
        scope = json.dumps([owner, account, mailbox_binding(config), dry_run])
        digest = hashlib.sha256(scope.encode()).hexdigest()
        self.path = registry.path.with_name(f".{registry.path.name}.automatic-state-{digest}")
        self.last_source, self.source_positions, self.pending_vectors = self._load()

    def _load(self):
        """Accept only a private operator-owned cursor file."""
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return "", {}, {}
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600):
                raise PreviewError("configuration_invalid")
            if info.st_size <= MAX_STATE_BYTES:
                try:
                    last_source, positions, queued = json.load(file)
                    if isinstance(last_source, str) and isinstance(positions, dict) and isinstance(queued, dict):
                        return last_source, positions, queued
                except (ValueError, TypeError, RecursionError):
                    pass
        return "", {}, {}

    def ordered_sources(self, folders):
        """Resume after the last visited folder, even when LIST order changes."""
        ordered = sorted(set(folders))
        start = bisect_right(ordered, self.last_source)
        self.source_positions = {
            folder: self.source_positions[folder] for folder in ordered if folder in self.source_positions
        }
        self.pending_vectors = {
            folder: self.pending_vectors[folder] for folder in ordered if folder in self.pending_vectors
        }
        return ordered[start:] + ordered[:start]

    def source_position(self, folder, validity, newest):
        """Return the last observed UID and the next older range in this generation."""
        position = self.source_positions.get(folder)
        if isinstance(position, (list, tuple)) and len(position) == 3 and position[0] == validity:
            _, ceiling, observed = position
            if type(ceiling) is int and type(observed) is int and 0 <= ceiling <= observed <= newest:
                return observed, ceiling or observed
        return newest, newest

    def advance_source(self, folder, validity, newest, remaining_ceiling):
        """Save the arrival watermark and the next older range."""
        self.last_source = folder
        self.source_positions[folder] = (validity, remaining_ceiling, newest)

    def take_retries(self, folder, validity, newest, cap):
        """Reserve a bounded retry slice for the current UID namespace."""
        record = self.pending_vectors.pop(folder, None)
        if not isinstance(record, (list, tuple)) or len(record) != 2 or record[0] != validity or not isinstance(record[1], list):
            return []
        pending = [uid for uid in record[1] if type(uid) is int and 1 <= uid <= newest]
        limit = min(MAX_RETRY_UIDS, cap - 2)
        self.pending_vectors[folder] = (validity, pending[limit:])
        return pending[:limit]

    def record_vector_status(self, folder, validity, uid, waiting):
        """Rotate unscored UIDs back into the queue and remove resolved UIDs."""
        generation, pending = self.pending_vectors.get(folder, (validity, []))
        if generation != validity:
            pending = []
        if uid in pending:
            pending.remove(uid)
        if waiting:
            pending.append(uid)
        if pending:
            self.pending_vectors[folder] = (validity, pending[-MAX_PENDING_UIDS:])
        else:
            self.pending_vectors.pop(folder, None)

    def save(self):
        """Replace the cursor after a complete read-only pass."""
        pending = self.path.with_name(self.path.name + ".pending")
        pending.unlink(missing_ok=True)
        fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump((self.last_source, self.source_positions, self.pending_vectors), file)
            os.replace(pending, self.path)
        finally:
            pending.unlink(missing_ok=True)


def source_uids(imap, folder, validity, newest, cap, deadline, state):
    """Share the search and fetch budgets between retries, arrivals and older mail."""
    requested = set(state.take_retries(folder, validity, newest, cap))
    retries = []
    if requested:
        # Keep each UID explicit so this search never pays for a sparse UID interval.
        sequence = ",".join(f"{uid}:{uid}" for uid in sorted(requested))
        time_remaining(deadline)
        retries = sorted(requested.intersection(imap.search(["UID", sequence, "UNSEEN", "UNDELETED"])),
                         reverse=True)
    window = UID_WINDOW - len(requested)
    retry_uids = set(retries)
    cap -= len(retries)
    observed, older_ceiling = state.source_position(folder, validity, newest)
    arrival_window = window // 2 if older_ceiling else window
    arrival_first = max(observed + 1, newest - arrival_window + 1)
    arrivals = [uid for uid in search_uids(imap, arrival_first, newest, deadline, unread=True)
                if uid not in retry_uids]

    older_window = window - (newest - arrival_first + 1)
    older_first = max(1, older_ceiling - older_window + 1)
    older = [uid for uid in search_uids(imap, older_first, older_ceiling, deadline, unread=True)
             if uid not in retry_uids]

    # Reserve room for both ranges when both contain unread messages.
    arrival_share = min(len(arrivals), (cap + 1) // 2)
    older_sample = older[:cap - arrival_share]
    arrival_sample = arrivals[:cap - len(older_sample)]
    remaining_ceiling = older_sample[-1] - 1 if len(older_sample) < len(older) else older_first - 1
    truncated = (arrival_first > observed + 1 or older_ceiling < observed or older_first > 1
                 or len(arrival_sample) < len(arrivals) or len(older_sample) < len(older))
    return arrival_sample + older_sample + retries, remaining_ceiling, truncated
