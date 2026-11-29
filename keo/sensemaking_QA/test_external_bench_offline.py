#!/usr/bin/env python3
"""Offline checks for the GraphRAG-Bench and GRBench loader. No downloads."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from external_bench import (  # noqa: E402
    detect_benchmark,
    load_benchmark,
    rouge_l,
    score_predictions,
    to_keo_question,
)
from offline_harness import run_suite  # noqa: E402


def test_both_layouts_become_keo_questions():
    bench = {
        "id": "Medical-1",
        "question": "What is the most common skin cancer?",
        "answer": "Basal cell carcinoma",
        "question_type": "Fact Retrieval",
        "evidence": ["Basal cell carcinoma is common."],
    }
    gr = {
        "qid": "0",
        "question": "What brand is this battery?",
        "answer": "Dolica",
        "level": "easy",
    }
    assert detect_benchmark([bench]) == "graphrag_bench"
    assert detect_benchmark([gr]) == "grbench"
    keo = to_keo_question(bench, "graphrag_bench")
    assert keo["id"] == "Medical-1" and keo["gold_answer"].startswith("Basal")
    other = to_keo_question(gr, "grbench")
    assert other["id"] == "0" and other["level"] == "easy"
    print("  both layouts map onto id, question, gold_answer")


def test_score_is_rouge_and_missing_ids_are_counted():
    assert rouge_l("basal cell carcinoma", "Basal cell carcinoma is common.") > 0.5
    assert rouge_l("", "gold") == 0.0
    questions = [
        {"id": "a", "gold_answer": "basal cell carcinoma"},
        {"id": "b", "gold_answer": "fuel filter"},
    ]
    preds = [{"id": "a", "generated_answer": "basal cell carcinoma"}]
    summary = score_predictions(questions, preds)
    assert summary["n_scored"] == 1 and summary["n_missing"] == 1
    assert summary["rouge_l"] == 1.0
    print("  one exact prediction scores 1; the other id is missing")


def test_file_round_trip():
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "novel_questions.json")
        json.dump([
            {"id": "Novel-1", "question": "Who lives there?", "answer": "Heath",
             "question_type": "Fact Retrieval"},
            {"id": "Novel-2", "question": "Why leave?", "answer": "Winter",
             "question_type": "Complex Reasoning"},
        ], open(path, "w"))
        bundle = load_benchmark(path, limit=1)
        assert bundle["benchmark"] == "graphrag_bench"
        assert bundle["n"] == 1
        assert bundle["questions"][0]["id"] == "Novel-1"
    print("  file load respects the limit")


if __name__ == "__main__":
    run_suite("external bench", [
        ("layouts", test_both_layouts_become_keo_questions),
        ("score", test_score_is_rouge_and_missing_ids_are_counted),
        ("file", test_file_round_trip),
    ])
