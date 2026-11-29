#!/usr/bin/env python3
"""Offline checks for official-baseline resume and scoring. No API calls."""

from __future__ import annotations

import os
import tempfile

from official_baselines import (
    load_benchmark_rows,
    load_successes,
    sampling_kwargs_for_luna,
    score_successes,
    write_json,
    write_rows,
)


def test_failed_answer_is_retried_and_left_out_of_the_mean():
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "local.json")
        write_rows(path, [
            {"id": "a", "generated_answer": "beta blocker", "gold_answer": "beta blocker"},
            {"id": "b", "generated_answer": "", "gold_answer": "aspirin", "error": "timeout"},
        ])
        kept = load_successes(path)
        assert list(kept) == ["a"]
        scored = score_successes([
            {"id": "a", "generated_answer": "beta blocker"},
            {"id": "b", "generated_answer": "", "error": "timeout"},
        ], {"a": "beta blocker", "b": "aspirin"})
        assert scored["n"] == 1
        assert scored["errors"] == 1
        assert scored["rouge_l"] == 1.0


def test_questions_require_a_gold_answer():
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "q.json")
        write_json(path, [{"id": "a", "question": "What failed?"}])
        try:
            load_benchmark_rows(path)
        except ValueError as exc:
            assert "gold" in str(exc)
        else:
            raise AssertionError("missing gold should fail")


def test_luna_sampling_kwargs_drop_temperature():
    cleaned = sampling_kwargs_for_luna({"temperature": 0, "max_tokens": 300, "top_p": 1})
    assert "temperature" not in cleaned
    assert "top_p" not in cleaned
    assert cleaned["max_completion_tokens"] == 300
    assert "max_tokens" not in cleaned


def main() -> None:
    test_failed_answer_is_retried_and_left_out_of_the_mean()
    test_questions_require_a_gold_answer()
    test_luna_sampling_kwargs_drop_temperature()
    print("OK: official baseline checks passed")


if __name__ == "__main__":
    main()
