"""Run sequential Indexed Preview requests over a private POSIX socket."""

import atexit
import json
import logging
import signal
import socket
import subprocess
import sys
from threading import Lock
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


def _valid_result(result):
    """Check the response shape before it can reach proposal publication."""
    fields = {
        "counts": dict, "decisions": list, "_mailbox_binding": str, "_configuration_revision": str,
        "_destination_generations": dict, "_filing_generations": dict, "_source_evidence": list,
    }
    return (
        isinstance(result, dict)
        and all(isinstance(result.get(key), kind) for key, kind in fields.items())
        and len(result["decisions"]) == len(result["_source_evidence"]) <= MAX_SELECTION
        and all(isinstance(item, dict) and {"source_folder", "uidvalidity", "uid", "destination"} <= item.keys()
                for item in result["decisions"])
    )


class PreviewWorker:
    """Own at most one subprocess in this API process and serialize its requests."""

    def __init__(self):
        """Keep subprocess creation lazy so a preloaded app never starts a worker."""
        self._lock = Lock()
        self._process = self._socket = self._scope = None

    def _start(self, scope):
        """Launch with only the private socket descriptor in process arguments."""
        parent, child = socket.socketpair()
        try:
            with child:
                fd = child.fileno()
                self._process = subprocess.Popen(
                    [sys.executable, "-m", "ish.reusable_preview", str(fd)], pass_fds=(fd,),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        except BaseException:
            parent.close()
            raise
        self._socket = parent
        self._scope = scope

    def _discard(self):
        """Close the channel, kill and reap the child before releasing its slot."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process = None
        self._scope = None

    def close(self):
        """Reap the child when the API worker exits gracefully."""
        with self._lock:
            self._discard()

    def run(self, registry, owner, account, *, include_review=False, after=(0, 0, 0)):
        """Return one verified reply without replaying failed requests."""
        deadline = monotonic() + preview_runner.DEADLINE_SECONDS
        if not self._lock.acquire(timeout=max(0, deadline - monotonic())):
            raise preview_runner.PreviewError("deadline_exceeded")
        try:
            _remaining(deadline)
            stat = registry.path.stat()
            identity = [str(registry.path), owner, account]
            scope = (*identity, stat.st_dev, stat.st_ino, *revision_environment())
            if self._scope != scope or self._process.poll() is not None:
                self._discard()
                _remaining(deadline)
                self._start(scope)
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
            self._discard()
            code = "deadline_exceeded" if monotonic() >= deadline else "preview_failed"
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
