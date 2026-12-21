"""Measure registry indexing with synthetic IMAP and a deterministic embedding provider."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import time

from pytest import MonkeyPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from fake_imap import FakeMailboxMessage
from test_account_indexing import DESTINATIONS, register_index_account, run_pass, synthetic_mailbox
from ish import account_indexing
from ish.account_mailbox import mailbox_binding
from ish.account_configuration import AccountConfigurationService
from ish.account_registry import AccountRegistry
from ish.embedding_recovery import EmbeddingService, activate_new_messages, training_profile_selection


def measure(size, directory, patch):
    """Run cold, mixed, warm and ordinary-arrival phases through index_account."""
    registry, account = register_index_account(Path(directory).resolve(), patch)
    mailbox = synthetic_mailbox()
    for folder in DESTINATIONS:
        mailbox.folders[folder].clear()
        mailbox.next_uids[folder] = 1

    def append(number, folder):
        return mailbox.append(folder, FakeMailboxMessage(
            f"Synthetic receipt {number // 2}", f"sender{number % 2}@example.test", "reader@example.test",
            f"Offline body {number // 2} " + "receipt payment delivery " * (1 + (number // 2) % 12),
        ))

    for i in range(size):
        append(i, DESTINATIONS[i % len(DESTINATIONS)])
    binding = mailbox_binding(AccountConfigurationService(registry).resolve("owner", account).values)
    activate_new_messages(registry, "owner", account, binding,
                          "openai/body-only-8192/text-embedding-3-small/v1")
    body_batches, request_batches, sent = [], [], set()
    original_fetch = mailbox.fetch
    read_window = account_indexing._read_window
    known_reads = []

    def window(*args, **kwargs):
        result = read_window(*args, **kwargs)
        _, _, uids, messages, oversized = result
        known_reads.append(len(uids) - len(messages) - len(oversized))
        return result

    patch.setattr(account_indexing, "_read_window", window)

    def fetch(uids, fields):
        if fields != ["RFC822.SIZE"]:
            body_batches.append(len(uids))
        return original_fetch(uids, fields)

    mailbox.fetch = fetch

    def embed(profile, texts):
        request_batches.append(len(texts))
        assert not sent.intersection(texts)
        sent.update(texts)
        return [[1.0] * profile.dimension for _ in texts]

    observations = 0

    def phase(target, *, complete, arrival=None):
        nonlocal registry, observations
        registry = AccountRegistry(registry.path)
        body_batches.clear()
        request_batches.clear()
        known_reads.clear()
        start = time.perf_counter()
        passes = reused = idle_delays = yields = 0
        while True:
            service = EmbeddingService(embed=embed, allow_provider=True,
                                       limit=16 if args.baseline else 64)
            adapter = (dict(ensure_embedding=service.ensure_embedding) if args.baseline
                       else dict(ensure_embeddings=service.ensure_embeddings))
            result = run_pass(registry, account, mailbox, select_profile=training_profile_selection, **adapter)
            assert result["status"] == "complete", result
            passes += 1
            added = result["indexed"]
            observations += added
            reused += result["embeddings"]["reused"]
            if arrival is not None and passes == 1:
                with registry._connect(read_only=True) as db:
                    assert db.execute(
                        "SELECT 1 FROM index_observations WHERE folder=? AND uid=?", arrival,
                    ).fetchone()
            if observations >= target and (not complete or not result["embeddings"]["pending"]):
                break
            assert passes < size
            if args.baseline or not result.get("backlog"):
                idle_delays += 1
            else:
                yields += 1
        return dict(passes=passes, indexed=observations, reused=reused, body_fetches=len(body_batches),
                    body_messages=sum(body_batches), known_uid_hits=sum(known_reads), body_sizes=dict(sorted(Counter(body_batches).items())),
                    provider_requests=len(request_batches), unique_misses=sum(request_batches),
                    provider_sizes=dict(sorted(Counter(request_batches).items())),
                    wall_s=round(time.perf_counter() - start, 3), simulated_idle_wait_s=30 * idle_delays,
                    simulated_yield_s=round(.1 * yields, 1))

    cold = phase(size // 4, complete=False)
    first = append(size, "INBOX")
    for i in range(size + 1, size + 6):
        append(i, "INBOX")
    mixed = phase(size + 6, complete=True, arrival=("INBOX", first))
    warm = phase(size + 6, complete=True)
    for i in range(size + 6, size + 9):
        append(i, "INBOX")
    return dict(size=size, cold=cold, mixed=mixed, warm=warm, normal=phase(size + 9, complete=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Use the PR #58 limit and cadence")
    parser.add_argument("--sizes", nargs="+", type=int, default=[2_000, 16_000])
    args = parser.parse_args()
    for size in args.sizes:
        with tempfile.TemporaryDirectory() as directory, MonkeyPatch.context() as patch:
            print(json.dumps(measure(size, directory, patch)), flush=True)
