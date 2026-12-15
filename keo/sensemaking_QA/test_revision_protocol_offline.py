#!/usr/bin/env python3
"""Offline checks for the review-response helpers. No API calls."""

from __future__ import annotations

import os
import sys

import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_harness import run_suite  # noqa: E402
from revision_protocol import (  # noqa: E402
    HOLISTIC_ANCHORS,
    MEDICAL_ANCHORS,
    MEDICAL_CRITERIA,
    closed_book_judge_record,
    copy_with_relations_stripped,
    edge_supported_by_record,
    holistic_anchor_block,
    empty_medical_scores,
    medical_anchor_block,
    medical_judge_messages,
    select_judge_disagreements,
    support_rate,
)


def test_edge_support_requires_both_endpoints():
    record = "The fuel sumps were frozen and the engine quit during climb, caused by ice."
    yes = edge_supported_by_record("fuel sumps", "engine quit", record, "caused by")
    assert yes["supported"] and yes["loose_supported"]
    assert yes["relation_attested"]
    split = edge_supported_by_record(
        "engine quit", "fuel sumps", "the engine later quit; earlier the fuel and the sumps froze"
    )
    assert not split["supported"]
    assert split["loose_supported"]

    one_sided = edge_supported_by_record("fuel sumps", "hydraulic leak", record)
    assert not one_sided["supported"]
    assert one_sided["head_in_record"]
    assert not one_sided["tail_in_record"]

    # A one-letter token must not count as finding the entity in the record.
    assert not edge_supported_by_record("a", "engine quit", record)["head_in_record"]
    print("  support: both endpoints required; short tokens ignored")


def test_support_rate_counts_only_fully_supported_edges():
    edges = [
        {"head": "fuel sumps", "tail": "engine quit",
         "record": "fuel sumps frozen, engine quit"},
        {"head": "fuel sumps", "tail": "gear collapse",
         "record": "fuel sumps frozen, engine quit"},
    ]
    summary = support_rate(edges)
    assert summary["n_edges"] == 2
    assert summary["n_supported"] == 1
    assert summary["support_rate"] == 0.5
    print("  support rate: 1/2")


def test_stripped_copy_keeps_endpoints_and_drops_labels():
    g = nx.DiGraph()
    g.add_edge("engine quit", "fuel sumps", relation="caused_by", weight=4.0)
    g.add_edge("fuel sumps", "winter ops", relationship="associated_with", weight=1.0)
    stripped = copy_with_relations_stripped(g)

    assert set(stripped.edges()) == set(g.edges())
    assert set(stripped.nodes()) == set(g.nodes())
    for _, _, data in stripped.edges(data=True):
        assert data.get("relation", data.get("relationship")) == "related_to"
        assert data["weight"] in (4.0, 1.0)
    # The source graph is unchanged.
    assert g["engine quit"]["fuel sumps"]["relation"] == "caused_by"
    print("  strip: endpoints and weights kept, labels blanked")


def test_anchors_cover_every_score():
    for name, levels in HOLISTIC_ANCHORS.items():
        assert set(levels) == {1, 2, 3, 4, 5}, name
        assert all(levels[s].strip() for s in levels)
    block = holistic_anchor_block()
    assert "1 =" in block and "5 =" in block
    assert "Global Perspective" in block
    print("  anchors: five levels on each dimension")


def test_disagreement_queue_is_the_large_gaps():
    rows = [
        {"id": "q1", "judges": {"haiku": 2.0, "sonnet": 4.0}},
        {"id": "q2", "judges": {"haiku": {"overall": 3.0}, "sonnet": {"overall": 3.2}}},
        {"id": "q3", "judges": {"haiku": 4.5}},  # missing sonnet
        {"id": "q4", "judges": {"haiku": 1.0, "sonnet": 3.5}},
    ]
    picked = select_judge_disagreements(rows, "haiku", "sonnet", min_gap=0.5)
    assert [r["id"] for r in picked] == ["q4", "q1"]
    assert picked[0]["gap"] == 2.5
    assert select_judge_disagreements([], "haiku", "sonnet") == []
    print("  disagreements: q4 then q1; small gap and missing judge dropped")


def test_medical_rubric_is_not_the_aviation_rubric():
    assert set(MEDICAL_CRITERIA) == set(MEDICAL_ANCHORS)
    for name, levels in MEDICAL_ANCHORS.items():
        assert set(levels) == {1, 2, 3, 4, 5}, name
    block = medical_anchor_block()
    assert "Coverage:" in block
    assert "Global Perspective" not in block
    messages = medical_judge_messages(
        "What is the primary risk factor?",
        "Sun exposure.",
        "UV radiation exposure is a primary risk factor.",
    )
    text = "\n".join(message["content"] for message in messages)
    assert "Reference answer:" in text
    for banned in ("aviation", "maintainer", "dataset-wide", "Global Perspective"):
        assert banned not in text, banned
    aviation = holistic_anchor_block()
    assert "Global Perspective:" in aviation
    assert "Coverage:" not in aviation
    print("  medical rubric: five reference anchors, no aviation wording")
    blank = empty_medical_scores()
    assert blank["coverage"] == blank["directness"] == blank["specificity"] == 1.0
    assert blank["consistency"] == blank["restraint"] == 5.0
    assert 3.0 not in blank.values()


def test_closed_book_record_has_no_context():
    rec = closed_book_judge_record({"id": "q9", "question": "What fails in winter?"}, "I do not know.")
    assert rec["method"] == "closed_book"
    assert rec["context"] == "" and rec["retrieved_context"] == ""
    assert rec["answer"] == "I do not know."
    print("  closed book: scorable record, empty context")


if __name__ == "__main__":
    run_suite("revision protocol", [
        ("edge support", test_edge_support_requires_both_endpoints),
        ("support rate", test_support_rate_counts_only_fully_supported_edges),
        ("label strip", test_stripped_copy_keeps_endpoints_and_drops_labels),
        ("rubric anchors", test_anchors_cover_every_score),
        ("judge disagreements", test_disagreement_queue_is_the_large_gaps),
        ("medical rubric", test_medical_rubric_is_not_the_aviation_rubric),
        ("closed-book record", test_closed_book_record_has_no_context),
    ])
