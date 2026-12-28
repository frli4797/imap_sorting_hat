"""Offline behavior checks for the removable PR 7 evaluation."""

from dataclasses import replace
from email.message import EmailMessage
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from ish.embedding_compatibility import LEGACY_INPUT, STRUCTURED_INPUT, embedding_text
from ish.embedding_tokens import _cl100k
from ish.message import Message

path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_embedding_profile.py"
spec = spec_from_file_location("evaluate_embedding_profile", path)
evaluation = module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_current_inputs_remain_exact_and_candidate_uses_the_mime_alternative():
    raw = EmailMessage()
    raw["Subject"] = "Example"
    raw.set_content("Selected plain text")
    raw.add_alternative("<p>Unselected alternative</p>", subtype="html")
    example = evaluation.raw_example("indexed/1", "Filed", raw)
    inputs = evaluation.format_inputs(example)
    assert inputs["current_body_chars"] == embedding_text(example.stored, LEGACY_INPUT)
    assert inputs["current_structured_chars"] == embedding_text(example.stored, STRUCTURED_INPUT)
    assert "Unselected alternative" in inputs["current_body_chars"]
    assert inputs["subject_body_chars"] == "Example\nSelected plain text"

    raw = EmailMessage()
    raw["Subject"] = "Example"
    raw.set_content("  ")
    raw.add_alternative("<p>中文 café</p>", subtype="html")
    assert evaluation.format_inputs(evaluation.raw_example("indexed/2", "Filed", raw))["subject_body_chars"] == "Example\n中文 café"


def test_token_prefix_drops_an_incomplete_utf8_character():
    clipped = evaluation.token_prefix("a🙂", 2)
    assert clipped == "a"
    assert len(_cl100k().encode_ordinary(clipped)) <= 2
    assert evaluation.token_prefix("a🙂", 3) == "a🙂"


def test_groups_connect_across_variants_without_cross_candidate_matches():
    rows = [
        {"short": "same", "long": "ordinary"},
        {"short": "same", "long": "joined"},
        {"short": "else", "long": "joined"},
        {"short": "joined", "long": "same"},
    ]
    first, second, third, fourth = evaluation.connected_groups(rows)
    assert first == second == third
    assert fourth != first


def test_current_character_cap_collides_across_independent_labels():
    prefix = " text" * 1700
    inputs = [
        evaluation.format_inputs(evaluation.Example(key, folder, Message(None, "", "", "", prefix + tail)))
        for key, folder, tail in (("indexed/1", "A", " left"), ("history/1", "B", " right"))
    ]
    assert inputs[0]["current_body_chars"] == inputs[1]["current_body_chars"]
    assert inputs[0]["subject_body_tokens"] != inputs[1]["subject_body_tokens"]
    assert evaluation.connected_groups(inputs) == [0, 0]


def test_score_counts_use_explicit_denominators():
    scores = evaluation.score_counts([("A", "B", True, "short"), ("B", "B", False, "short")])
    assert scores["all"]["errors"] == 1
    assert scores["all"]["precision"] == 0
    assert scores["true_folders"]["A"]["coverage"] == 1
    assert scores["true_folders"]["B"]["coverage"] == 0
    assert scores["predicted_folders"]["B"]["accepted"] == 1
    assert evaluation.score_counts([("A", "A", False, "short")])["all"]["precision"] is None


def test_evaluation_shares_the_split_and_reports_exclusions():
    examples = evaluation.synthetic_corpus()
    report = evaluation.evaluate(examples)
    split = report["split"]
    assert split["fit"] and split["held_out"]
    assert {"index_only", "history_only"} <= report["sources"].keys()
    assert report["folders"]["Sparse"]["reason"] == "insufficient_messages"
    assert report["folders"]["Single input"]["reason"] == "insufficient_groups"
    fit, held = set(split["fit"]), set(split["held_out"])
    groups = evaluation.connected_groups([evaluation.format_inputs(example) for example in examples])
    assert {group for example, group in zip(examples, groups, strict=True) if example.key in fit}.isdisjoint(
        group for example, group in zip(examples, groups, strict=True) if example.key in held
    )
    assert report["excluded"] == 2
    assert report["candidates"]["current_body_chars"]["missing"] == 1
    assert report["candidates"]["current_body_chars"]["over_budget"] == 1
    assert report["candidates"]["subject_body_tokens"]["over_budget"] == 0
    for result in report["candidates"].values():
        assert result["fit"] == split["fit"] and result["held_out"] == split["held_out"]
        assert result["scores"]["all"]["evaluated"] == len(split["held_out"])
    assert report["candidates"]["subject_body_tokens"]["inputs"] == report["candidates"]["subject_body_tokens_512"]["inputs"]


def test_retained_prefix_is_preserved_when_subject_is_missing():
    body = "Subject: Imported. Original decoded text"
    record = evaluation.Example("history/1", "Filed", Message(None, "", "", "", body))
    assert evaluation.format_inputs(record)["subject_body_chars"] == body
    record = evaluation.Example("history/2", "Filed", Message(None, "", "", "Imported", body))
    assert evaluation.format_inputs(record)["subject_body_chars"] == "Imported\nOriginal decoded text"


def test_unsplittable_common_cohort_reports_no_comparison():
    base = evaluation.Example("indexed/1", "Filed", Message(None, "", "", "One", "Same"))
    report = evaluation.evaluate([replace(base, key=f"indexed/{i}") for i in range(10)])
    assert report["folders"]["Filed"]["reason"] == "insufficient_groups"
    assert report["split"] == {"fit": [], "held_out": []}
    assert all(value["scores"] is None for value in report["candidates"].values())
