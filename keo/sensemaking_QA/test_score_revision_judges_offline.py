#!/usr/bin/env python3
"""Offline checks for paired revision-judge scores. No API calls."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_harness import run_suite  # noqa: E402
from revision_protocol import select_judge_disagreements  # noqa: E402
from score_revision_judges import (  # noqa: E402
    item_score,
    judge_rows,
    paired_delta,
    scores_by_question,
)


def _metrics(score: float) -> dict:
    return {
        "global_perspective": score,
        "theme_identification": score,
        "synthesis_quality": score,
        "strategic_value": score,
        "pattern_recognition": score,
    }


def test_item_score_is_the_five_criterion_mean():
    assert item_score(_metrics(3)) == 3
    mixed = _metrics(2)
    mixed["theme_identification"] = 4
    assert item_score(mixed) == 2.4
    assert item_score({"global_perspective": 3}) is None


def test_scores_follow_question_id_across_methods():
    evaluation = {
        "by_method": {
            "keo_shuf": {
                "individual_evaluations": [
                    {"question_id": "q1", "global_metrics": _metrics(2)},
                    {"question_id": "q2", "global_metrics": _metrics(4)},
                ]
            }
        }
    }
    assert scores_by_question(evaluation) == {"q1": 2.0, "q2": 4.0}


def test_paired_delta_uses_shared_ids_only():
    row = paired_delta({"q1": 2.0, "q2": 4.0}, {"q1": 3.0, "q9": 1.0})
    assert row["n"] == 1
    assert row["mean_delta"] == -1.0
    assert row["mean_left"] == 2.0
    assert row["mean_right"] == 3.0


def test_judge_rows_keep_only_shared_questions():
    questions = [{"id": "q1", "question": "Why?"}, {"id": "q2", "question": "When?"}]
    rows = judge_rows(questions, "haiku", {"q1": 2.0}, "sonnet", {"q1": 4.0, "q2": 3.0})
    assert len(rows) == 1
    picked = select_judge_disagreements(rows, "haiku", "sonnet", min_gap=0.5)
    assert picked[0]["gap"] == 2.0


if __name__ == "__main__":
    run_suite(
        "score revision judges",
        [
            ("item score", test_item_score_is_the_five_criterion_mean),
            ("question ids", test_scores_follow_question_id_across_methods),
            ("paired delta", test_paired_delta_uses_shared_ids_only),
            ("judge rows", test_judge_rows_keep_only_shared_questions),
        ],
    )
