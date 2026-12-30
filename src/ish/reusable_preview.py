"""Run sequential Indexed Preview requests over a private POSIX socket."""

import atexit
import json
import logging
import re
import signal
import socket
import subprocess
import sys
from threading import Condition, Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from . import preview_runner
from .account_configuration import revision_environment
from .move_store import MAX_SELECTION

REQUEST_BYTES = 16 * 1024
RESPONSE_BYTES = 8 * 1024 * 1024


def _remaining(deadline):
    """Enforce the same absolute deadline across queueing and transport."""
    if deadline is None:
        return None
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _read(sock, size, deadline):
    """Read exactly one bounded frame segment or fail on a partial stream."""
    data = bytearray()
    while len(data) < size:
        sock.settimeout(_remaining(deadline))
        chunk = sock.recv(min(size - len(data), 64 * 1024))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def _receive(sock, limit, deadline=None):
    """Reject oversized messages before allocating the body."""
    size = int.from_bytes(_read(sock, 4, deadline), "big")
    if not 0 < size <= limit:
        raise ValueError
    return json.loads(_read(sock, size, deadline))


def _send(sock, data, limit, deadline):
    """Write length-prefixed JSON within the remaining time."""
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > limit:
        raise ValueError
    sock.settimeout(_remaining(deadline))
    sock.sendall(len(payload).to_bytes(4, "big") + payload)


def _uid(value):
    """Check the wire representation of an IMAP UID or UIDVALIDITY."""
    return type(value) is int and 1 <= value < 2 ** 32


def _text(value):
    """Require nonempty text that SQLite can encode."""
    return isinstance(value, str) and bool(value.encode("utf-8"))


def _valid_result(result):
    """Validate all nested fields used to publish proposals and filing evidence."""
    fields = {
        "counts": dict, "decisions": list, "_mailbox_binding": str, "_configuration_revision": str,
        "_destination_generations": dict, "_filing_generations": dict, "_source_evidence": list,
    }
    if not isinstance(result, dict) or not all(isinstance(result.get(key), kind) for key, kind in fields.items()):
        return False
    if not _text(result["_mailbox_binding"]) or not _text(result["_configuration_revision"]):
        return False

    decisions, evidence = result["decisions"], result["_source_evidence"]
    if not len(decisions) == len(evidence) <= MAX_SELECTION:
        return False
    publication = result.get("_model_publication")
    if publication is not None and not _text(publication):
        return False
    generations = result["_destination_generations"]
    for folders in (generations, result["_filing_generations"]):
        if not all(_text(folder) and _uid(validity) for folder, validity in folders.items()):
            return False

    for item, proof in zip(decisions, evidence):
        if not isinstance(item, dict) or {"row_ref", "proposal_id"}.intersection(item):
            return False
        if not _text(item.get("source_folder")) or not _uid(item.get("uidvalidity")) or not _uid(item.get("uid")):
            return False
        if proof is not None and not (
            isinstance(proof, list) and len(proof) == 2 and type(proof[0]) is int and 1 <= proof[0] < 2 ** 63
            and isinstance(proof[1], str) and re.fullmatch(r"decoded-v1:[0-9a-f]{64}", proof[1])
        ):
            return False
        if "destination" not in item:
            return False
        destination = item["destination"]
        if destination is not None and not (
            _text(destination) and destination in generations and publication is not None and proof is not None
        ):
            return False
    return True


def _spawn():
    """Launch with only the private socket descriptor in process arguments."""
    parent, child = socket.socketpair()
    try:
        with child:
            fd = child.fileno()
            process = subprocess.Popen(
                [sys.executable, "-m", "ish.reusable_preview", str(fd)], pass_fds=(fd,),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except BaseException:
        parent.close()
        raise
    return parent, process


def _stop(sock, process):
    """Retire an owned socket and child."""
    if sock is not None:
        sock.close()
    if process is not None:
        process.kill()
        process.wait()


def _registry_identity(path):
    """Distinguish a replacement registry at the same path."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


class _Lifecycle:
    """Own launch and cleanup while the request thread borrows the connection."""

    def __init__(self, path, deadline):
        """Start one daemon lifecycle thread whose completion releases the slot."""
        self.done = Event()
        self._state = Condition()
        self._ready = self._retiring = self._checking = False
        self._accepted = self._connection = self._matches = None
        thread = Thread(target=self._run, args=(path, deadline), daemon=True)
        try:
            thread.start()
        except RuntimeError:
            raise OSError from None

    def _run(self, path, deadline):
        """Check the registry, offer a connection, and own the child through retirement."""
        connection = None
        try:
            try:
                _remaining(deadline)
                identity = _registry_identity(path)
                _remaining(deadline)
                connection = _spawn()
            except (OSError, ValueError):
                connection = None
            with self._state:
                self._connection = connection
                self._ready = True
                self._state.notify()
                self._state.wait_for(
                    lambda: self._accepted is not None, timeout=max(0, deadline - monotonic()),
                )
                accepted = self._accepted is True
                self._connection = None
            if accepted:
                self._check_until_retired(path, identity)
        finally:
            try:
                if connection is not None:
                    _stop(*connection)
            finally:
                self.done.set()

    def take(self, deadline):
        """Atomically accept a ready connection, or leave cleanup to the launcher."""
        with self._state:
            accepted = False
            try:
                if not self._state.wait_for(lambda: self._ready, timeout=_remaining(deadline)):
                    raise TimeoutError
                _remaining(deadline)
                if self._connection is None or self._retiring:
                    raise OSError
                accepted = True
                return self._connection
            finally:
                self._accepted = accepted
                self._state.notify()

    def _check_until_retired(self, path, identity):
        """Run requested filesystem checks off-thread without holding the handoff lock."""
        while True:
            with self._state:
                self._state.wait_for(lambda: self._checking or self._retiring)
                if self._retiring:
                    return
            try:
                matches = _registry_identity(path) == identity
            except (OSError, ValueError):
                matches = None
            with self._state:
                self._matches = matches
                self._checking = False
                self._state.notify_all()

    def registry_unchanged(self, deadline):
        """Wait within this caller's budget for a warm registry identity check."""
        with self._state:
            _remaining(deadline)
            self._checking = True
            self._state.notify_all()
            if not self._state.wait_for(lambda: not self._checking or self._retiring, timeout=_remaining(deadline)):
                raise TimeoutError
            _remaining(deadline)
            if self._retiring or self._matches is None:
                raise OSError
            return self._matches

    def retire(self):
        """Signal cleanup without waiting for native filesystem or process operations."""
        with self._state:
            self._retiring = True
            self._state.notify_all()


class PreviewWorker:
    """Own at most one subprocess in this API process and serialize its requests."""

    def __init__(self):
        """Keep subprocess creation lazy so a preloaded app never starts a worker."""
        self._lock = Lock()
        self._process = self._socket = self._scope = self._lifecycle = None

    def _start(self, path, scope, deadline):
        """Wait for any previous child to be reaped before starting another."""
        if self._lifecycle is not None and not self._lifecycle.done.wait(_remaining(deadline)):
            raise TimeoutError
        _remaining(deadline)
        self._lifecycle = None
        self._lifecycle = lifecycle = _Lifecycle(path, deadline)
        self._socket, self._process = lifecycle.take(deadline)
        self._scope = scope

    def _discard(self, deadline=None):
        """Retire the child, waiting only if the caller still has a budget."""
        self._socket = self._process = self._scope = None
        if self._lifecycle is not None:
            self._lifecycle.retire()
            if deadline is not None:
                self._lifecycle.done.wait(max(0, deadline - monotonic()))

    def close(self):
        """End the active child without a blocking join on a stalled lifecycle."""
        deadline = monotonic() + preview_runner.DEADLINE_SECONDS
        if not self._lock.acquire(timeout=preview_runner.DEADLINE_SECONDS):
            if (lifecycle := self._lifecycle) is not None:
                lifecycle.retire()
            return
        try:
            self._discard(deadline if self._scope is not None else None)
        finally:
            self._lock.release()

    def run(self, registry, owner, account, *, include_review=False, after=(0, 0, 0)):
        """Return one verified reply without replaying failed requests."""
        deadline = monotonic() + preview_runner.DEADLINE_SECONDS
        if not self._lock.acquire(timeout=max(0, deadline - monotonic())):
            raise preview_runner.PreviewError("deadline_exceeded")
        try:
            _remaining(deadline)
            identity = [str(registry.path), owner, account]
            scope = (*identity, *revision_environment())
            if self._scope != scope or not self._lifecycle.registry_unchanged(deadline):
                self._discard()
                _remaining(deadline)
                self._start(registry.path, scope, deadline)
            request_id = [uuid4().hex, *identity]
            _send(self._socket, [request_id, include_review, after, deadline], REQUEST_BYTES, deadline)
            reply = _receive(self._socket, RESPONSE_BYTES, deadline)
            _remaining(deadline)
            if not isinstance(reply, list) or len(reply) != 2 or reply[0] != request_id:
                raise ValueError
            envelope = reply[1]
            if isinstance(envelope, dict) and len(envelope) == 1:
                if isinstance(code := envelope.get("error"), str) and code in preview_runner.ERRORS:
                    if code == "deadline_exceeded":
                        self._discard()
                    raise preview_runner.PreviewError(code)
                if _valid_result(result := envelope.get("result")):
                    return result
            raise ValueError
        except TimeoutError:
            self._discard()
            raise preview_runner.PreviewError("deadline_exceeded") from None
        except (EOFError, OSError, ValueError, RecursionError):
            code = "deadline_exceeded" if monotonic() >= deadline else "preview_failed"
            self._discard(deadline)
            raise preview_runner.PreviewError(code) from None
        finally:
            self._lock.release()


def _serve(fd):
    """Run scoped requests without retaining any result or model between frames."""
    logging.disable(logging.CRITICAL)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    bound = None
    with socket.socket(fileno=fd) as sock:
        try:
            while True:
                identity, review, cursor, deadline = _receive(sock, REQUEST_BYTES)
                _, registry_path, owner, account = identity
                scope = (registry_path, owner, account)
                if bound is not None and bound != scope:
                    return
                bound = scope
                # A child whose parent disappears during a request still has the same hard stop.
                signal.setitimer(signal.ITIMER_REAL, _remaining(deadline))
                from .sorting_preview import preview_envelope

                _send(sock, [identity, preview_envelope(
                    [registry_path, owner, account, review, cursor], deadline=deadline,
                )], RESPONSE_BYTES, deadline)
                signal.setitimer(signal.ITIMER_REAL, 0)
                del identity, review, cursor, deadline
        except (EOFError, OSError, TypeError, ValueError, RecursionError):
            return


if __name__ == "__main__":
    _serve(int(sys.argv[1]))
else:
    worker = PreviewWorker()
    atexit.register(worker.close)
