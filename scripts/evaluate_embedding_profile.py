"""Reproduce the PR 7 comparison using synthetic inputs and local proxy vectors."""

from collections import Counter
from dataclasses import dataclass
from email.message import EmailMessage
import json
from math import ceil
from time import perf_counter

from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import HashingVectorizer

from ish.account_training import _partition
from ish.embedding_compatibility import LEGACY_INPUT, STRUCTURED_INPUT, STANDALONE_CHARS, embedding_text
from ish.embedding_tokens import MAX_INPUT_TOKENS, _cl100k
from ish.imap import BODY_KEY, HEADER_KEY, parse_message
from ish.message import Message
from ish.model_training import balanced_forest
from ish.settings import (
    DEFAULT_CLASSIFICATION_PROBABILITY_THRESHOLD as PROBABILITY,
    DEFAULT_CLASSIFICATION_RUNNER_UP_GAP_THRESHOLD as GAP,
)
from ish.sorting_decision import confidence_decision, rank_predictions


@dataclass(frozen=True)
class Example:
    """One synthetic indexed observation or retained record with its independent label."""

    key: str
    folder: str
    stored: Message
    decoded_body: str | None = None


def raw_example(key, folder, message):
    """Keep actual production decoding as the baseline and compare one MIME body locally."""
    raw = message.as_bytes()
    stored = parse_message({HEADER_KEY: raw, BODY_KEY: raw})
    plain = message.get_body(preferencelist=("plain",))
    body = plain.get_content().strip() if plain else ""
    if not body:
        html = message.get_body(preferencelist=("html",))
        if html:
            body = BeautifulSoup(html.get_content(), "html.parser").get_text(" ", strip=True)
    return Example(key, folder, stored, body)


def token_prefix(text, limit=MAX_INPUT_TOKENS):
    """Clip ordinary tokens and drop any incomplete trailing UTF-8 character."""
    tokenizer = _cl100k()
    tokens = tokenizer.encode_ordinary(text)
    if len(tokens) <= limit:
        return text
    while limit > 0:
        prefix = tokenizer.decode_bytes(tokens[:limit]).decode("utf-8", errors="ignore")
        if len(tokenizer.encode_ordinary(prefix)) <= limit:
            return prefix
        limit -= 1
    return ""


def format_inputs(example, *, complete=False):
    """Build the current references and controlled experimental inputs."""
    stored = example.stored
    subject = stored.subject or ""
    body = example.decoded_body
    if body is None:
        body = stored.body or ""
        if subject:
            body = body.removeprefix(f"Subject: {subject}. ")
    subject_body = "\n".join(part for part in (subject, body) if part)
    texts = {
        "current_body_chars": stored.body,
        "current_structured_chars": stored.embedding_text(),
        "subject_body_chars": subject_body,
        "subject_body_tokens": subject_body,
        "subject_body_sender": f"From: {stored.from_addr}\n{subject_body}" if stored.from_addr else subject_body,
        "subject_body_recipient": f"To: {stored.to_addr}\n{subject_body}" if stored.to_addr else subject_body,
    }
    if complete:
        return texts
    texts["current_body_chars"] = embedding_text(stored, LEGACY_INPUT) if stored.body is not None else None
    texts["current_structured_chars"] = embedding_text(stored, STRUCTURED_INPUT)
    texts["subject_body_chars"] = subject_body[:STANDALONE_CHARS]
    for name in ("subject_body_tokens", "subject_body_sender", "subject_body_recipient"):
        texts[name] = token_prefix(texts[name])
    return texts


def connected_groups(inputs):
    """Keep transitive ties over all candidate formats in one evaluation component."""
    parents = list(range(len(inputs)))

    def root(index):
        """Find the smallest component representative and shorten its path."""
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(inputs):
        for name, text in row.items():
            if text is not None:
                first = seen.setdefault((name, text), index)
                left, right = root(first), root(index)
                parents[max(left, right)] = min(left, right)
    return [root(index) for index in range(len(inputs))]


def score_counts(rows):
    """Report label errors and unchanged-threshold decisions with raw denominators."""
    def counts(group):
        """Leave precision undefined for a group without accepted decisions."""
        accepted = [(label, prediction) for label, prediction, keep, _ in group if keep]
        errors = sum(label != prediction for label, prediction, _, _ in group)
        incorrect = sum(label != prediction for label, prediction in accepted)
        correct = len(accepted) - incorrect
        return dict(evaluated=len(group), errors=errors, accepted=len(accepted), accepted_errors=incorrect,
                    precision=correct / len(accepted) if accepted else None,
                    coverage=len(accepted) / len(group) if group else None,
                    correct_accepted_share=correct / len(group) if group else None)

    folders = sorted({folder for expected, predicted, _, _ in rows for folder in (expected, predicted)})
    return {
        "all": counts(rows),
        "true_folders": {folder: counts([row for row in rows if row[0] == folder]) for folder in folders},
        "predicted_folders": {folder: counts([row for row in rows if row[1] == folder]) for folder in folders},
        "length_bins": {bucket: counts([row for row in rows if row[3] == bucket])
                        for bucket in ("short", "medium", "long")},
    }


def _proxy(examples, texts, split, dimension):
    """Exercise the existing model and decision accounting with local hashing features."""
    started = perf_counter()
    fit, hold = split["fit"], split["held_out"]
    features = HashingVectorizer(n_features=dimension)
    model = balanced_forest().fit(features.transform([texts[key] for key in fit]), [examples[key].folder for key in fit])
    rows = []
    for key, scores in zip(hold, model.predict_proba(features.transform([texts[key] for key in hold])), strict=True):
        ranks = rank_predictions(scores, model.classes_)
        decision, *_ = confidence_decision(ranks, PROBABILITY, GAP)
        length = len(examples[key].stored.body or "")
        bucket = "short" if length <= 1024 else "medium" if length <= 8192 else "long"
        rows.append((examples[key].folder, ranks[0][1], decision == "confident", bucket))
    return dict(split, scores=score_counts(rows), local_proxy_seconds=perf_counter() - started)


def evaluate(examples):
    """Freeze one common cohort and split before measuring any model candidate."""
    examples = sorted(examples, key=lambda row: row.key)
    if not examples or len({row.key for row in examples}) != len(examples):
        raise ValueError("Supply unique synthetic observations or retained records.")
    started = perf_counter()
    inputs = [format_inputs(example) for example in examples]
    raw = [format_inputs(example, complete=True) for example in examples]
    tokenizer = _cl100k()
    token_counts = [{name: len(tokenizer.encode_ordinary(text)) if text is not None else None
                     for name, text in row.items()} for row in inputs]
    formatting_seconds = perf_counter() - started
    groups = connected_groups(inputs)
    cohort = [i for i, row in enumerate(token_counts) if all(n is not None and 1 <= n <= MAX_INPUT_TOKENS
                                                             for n in row.values())]
    labels = [examples[i].folder for i in cohort]
    group_ids = [groups[i] for i in cohort]
    sizes = Counter(labels)
    distinct = {folder: len({group for label, group in zip(labels, group_ids, strict=True) if label == folder})
                for folder in sizes}
    eligible = {folder for folder in sizes if sizes[folder] >= 10 and distinct[folder] >= 2}
    fit, hold, included = _partition(labels, group_ids, eligible, set(), set())
    original_sizes = Counter(example.folder for example in examples)
    folders = {}
    for folder, original in sorted(original_sizes.items()):
        count, n_groups = sizes[folder], distinct.get(folder, 0)
        reason = None
        if folder not in included:
            reason = ("insufficient_messages" if count < 10 else
                      "insufficient_groups" if n_groups < 2 else "split_conflict")
        folders[folder] = dict(examples=count, excluded=original - count, groups=n_groups, reason=reason)
    split = dict(fit=[examples[cohort[i]].key for i in fit], held_out=[examples[cohort[i]].key for i in hold])
    by_key = {example.key: example for example in examples}
    candidates = {}
    for name in inputs[0]:
        texts = {examples[i].key: inputs[i][name] for i in cohort}
        unique = {inputs[i][name]: token_counts[i][name] for i in cohort}
        rebuild = {row[name]: count[name] for row, count in zip(inputs, token_counts, strict=True)
                   if 1 <= (count[name] or 0) <= MAX_INPUT_TOKENS}
        # Match the registry's conservative byte bound for short inputs.
        budget_tokens = sum(len(text.encode("utf-8")) if len(text.encode("utf-8")) <= MAX_INPUT_TOKENS else n
                            for text, n in rebuild.items())
        data = dict(inputs=len(unique), exact_tokens=sum(unique.values()), rebuild_inputs=len(rebuild),
                    rebuild_tokens=sum(rebuild.values()), rebuild_budget_bound=budget_tokens,
                    cold_batch_lower_bound=max(ceil(len(rebuild) / 20), ceil(budget_tokens / 64_000)),
                    clipped=sum(old[name] != current[name] for old, current in zip(raw, inputs, strict=True)),
                    missing=sum(row[name] in (None, 0) for row in token_counts),
                    over_budget=sum((row[name] or 0) > MAX_INPUT_TOKENS for row in token_counts))
        for dimension in ((1536, 512) if name == "subject_body_tokens" else (1536,)):
            measurements = (_proxy(by_key, texts, split, dimension) if len(included) >= 2
                            else dict(split, scores=None, status="insufficient_comparable_folders"))
            key = name if dimension == 1536 else f"{name}_512"
            candidates[key] = dict(data, **measurements, dimension=dimension, vector_bytes=8 * dimension * len(unique))
    return dict(sources=Counter("history_only" if r.key.startswith("history/") else "index_only" for r in examples),
                cohort=len(cohort), excluded=len(examples) - len(cohort),
                groups=len(set(groups)), cohort_groups=len(set(group_ids)), folders=folders, split=split,
                formatting_seconds=formatting_seconds, candidates=candidates)


def synthetic_corpus():
    """Make deterministic short, clipped, contradictory and unsplittable examples."""
    examples = []
    for folder, term in (("Receipts", "purchase"), ("Travel", "itinerary"), ("Support", "ticket")):
        for index in range(12):
            tail = {1: " paragraph" * 1000, 3: " reminder" * 200}.get(index % 4, "")
            text = f"Filing example {index} for {term}.{tail} Final reference {index}."
            key = f"{'history' if index % 2 else 'indexed'}/{folder}/{index}"
            examples.append(Example(key, folder, Message(None, f"{term}@example.test", "team@example.test",
                                                         term, f"Subject: {term}. {text}")))
    shared = Message(None, "", "", "Shared", "Subject: Shared. Two independent labels")
    examples += [Example("history/shared", "Receipts", shared), Example("indexed/shared", "Support", shared)]
    examples += [Example(f"indexed/one/{i}", "Single input", shared) for i in range(10)]
    examples.append(Example("indexed/sparse", "Sparse", shared))
    examples.append(Example("indexed/over", "Receipts", Message(None, "", "", "Unicode", "🙂" * 9000)))
    examples.append(Example("history/missing", "Receipts", Message(None, "", "", "Retained header", None)))

    plain = EmailMessage()
    plain["Subject"] = "Purchase"
    plain.set_content("Selected purchase text")
    plain.add_alternative("<p>Discarded alternate text</p>", subtype="html")
    html = EmailMessage()
    html["Subject"] = "Itinerary"
    html.set_content(" ")
    html.add_alternative("<p>中文 café</p>", subtype="html")
    examples += [raw_example("indexed/plain", "Receipts", plain), raw_example("indexed/html", "Travel", html)]

    for position, (folder, subject, body) in enumerate((
        ("Receipts", "Different", "Subject: Shared. Two linked records"),
        ("Support", "Shared", "Subject: Shared. Two linked records"),
        ("Travel", "Shared", "Two linked records"),
    )):
        examples.append(Example(f"history/chain/{position}", folder, Message(None, "", "", subject, body)))
    return examples


if __name__ == "__main__":
    print(json.dumps(evaluate(synthetic_corpus()), indent=2, sort_keys=True))
