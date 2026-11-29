#!/usr/bin/env python3
"""Offline checks for the GraphRAG-Bench retrieval comparison. No API calls."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_harness import run_suite  # noqa: E402
from graphrag_bench_protocol import (  # noqa: E402
    chunk_corpus,
    dual_level_orders,
    fill_budget,
    knn_neighbors,
    retrieval_orders,
    rewired_neighbors,
    score_arm,
    shuffled_themes,
    stratified_sample,
    theme_members,
)


def test_chunks_cover_the_corpus_without_tiny_tails():
    text = "alpha " * 200
    chunks = chunk_corpus(text, size=120, overlap=20)
    assert chunks
    assert all(len(piece) >= 80 for piece in chunks)
    assert chunks[0].startswith("alpha")


def test_rewired_graph_keeps_degree_and_drops_original_neighbors():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(12, 4)).astype(np.float32)
    original = knn_neighbors(emb, k=3)
    rewired = rewired_neighbors(12, k=3, seed=1)
    assert all(len(n) == 3 for n in original)
    assert all(len(n) == 3 for n in rewired)
    assert original != rewired
    assert all(i not in n for i, n in enumerate(rewired))


def test_graph_order_adds_neighbors_and_budget_stops():
    sims = [0.1, 0.9, 0.2]
    neighbors = [[1], [0, 2], [1]]
    shuffled = [[2], [2], [0]]
    orders = retrieval_orders(sims, neighbors, shuffled, seed_count=1)
    assert orders["text"][0] == 1
    assert orders["graph"][:3] == [1, 0, 2]
    chunks = ["a" * 100, "b" * 100, "c" * 100]
    filled = fill_budget(chunks, orders["text"], budget=150)
    assert filled.startswith("b")
    assert len(filled) <= 150


def test_hybrid_mixes_a_specific_chunk_with_its_theme():
    rng = np.random.default_rng(2)
    emb = np.vstack([
        rng.normal(size=(6, 4)) + np.array([2, 0, 0, 0]),
        rng.normal(size=(6, 4)) + np.array([-2, 0, 0, 0]),
    ]).astype(np.float32)
    themes = theme_members(emb, n_themes=2, seed=1)
    assert sum(len(group) for group in themes) == 12
    shuffled = shuffled_themes(themes, seed=3)
    assert sorted(i for group in shuffled for i in group) == list(range(12))
    sims = [0.0] * 12
    sims[0] = 1.0
    orders = dual_level_orders(sims, themes, shuffled)
    assert orders["low"][0] == 0
    assert orders["hybrid"][0] == 0
    assert orders["hybrid"] != orders["hybrid_shuffled"]


def test_sample_and_score_use_gold_ids():
    rows = [
        {"id": "a", "question_type": "Fact Retrieval"},
        {"id": "b", "question_type": "Fact Retrieval"},
        {"id": "c", "question_type": "Complex Reasoning"},
    ]
    picked = stratified_sample(rows, per_type=1, seed=0)
    assert len(picked) == 2
    summary = score_arm(
        [{"id": "a", "generated_answer": "basal cell carcinoma"}],
        {"a": "basal cell carcinoma is common"},
    )
    assert summary["n"] == 1
    assert summary["rouge_l"] > 0


if __name__ == "__main__":
    run_suite(
        "graphrag bench protocol",
        [
            ("chunks", test_chunks_cover_the_corpus_without_tiny_tails),
            ("rewire", test_rewired_graph_keeps_degree_and_drops_original_neighbors),
            ("orders", test_graph_order_adds_neighbors_and_budget_stops),
            ("dual level", test_hybrid_mixes_a_specific_chunk_with_its_theme),
            ("score", test_sample_and_score_use_gold_ids),
        ],
    )
