#!/usr/bin/env python3
"""Offline checks for the GRBench healthcare retrieval comparison. No API calls."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_harness import run_suite  # noqa: E402
from grbench_protocol import build_context, flatten_graph  # noqa: E402


def _graph():
    return {
        "Compound_nodes": {
            "DB1": {
                "features": {"name": "Malathion", "node_type": "Compound"},
                "neighbors": {"Compound-causes-Side Effect": ["SE1", "missing"]},
            }
        },
        "Side_Effect_nodes": {
            "SE1": {
                "features": {"name": "Conjunctivitis", "node_type": "Side Effect"},
                "neighbors": {},
            }
        },
    }


def test_flatten_keeps_names_and_counts_dangling_ids():
    texts, neighbors, missing = flatten_graph(_graph())
    assert texts == ["Compound: Malathion", "Side Effect: Conjunctivitis"]
    assert neighbors[0] == [("Compound-causes-Side Effect", 1)]
    assert missing == 1


def test_text_context_has_names_and_graph_context_has_the_edge():
    texts, neighbors, _missing = flatten_graph(_graph())
    sims = [0.9, 0.1]
    text = build_context(texts, neighbors, sims, "text", budget=200, seed=1)
    graph = build_context(texts, neighbors, sims, "graph", budget=200, seed=1)
    shuffled = build_context(texts, neighbors, sims, "graph_shuffled", budget=200, seed=1)
    assert "Malathion" in text
    assert "Compound-causes-Side Effect" not in text
    assert "Compound-causes-Side Effect: Side Effect: Conjunctivitis" in graph
    assert "Compound-causes-Side Effect" in shuffled
    assert len(text) <= 200 and len(graph) <= 200


def test_budget_stops_before_a_long_neighbor_list():
    payload = {
        "Compound_nodes": {
            "DB1": {
                "features": {"name": "Zinc", "node_type": "Compound"},
                "neighbors": {"Compound-causes-Side Effect": ["SE1", "SE2"]},
            }
        },
        "Side_Effect_nodes": {
            "SE1": {"features": {"name": "A" * 80, "node_type": "Side Effect"}, "neighbors": {}},
            "SE2": {"features": {"name": "B" * 80, "node_type": "Side Effect"}, "neighbors": {}},
        },
    }
    texts, neighbors, _missing = flatten_graph(payload)
    graph = build_context(texts, neighbors, [1, 0, 0], "graph", budget=80, seed=1)
    assert len(graph) <= 80
    assert "B" * 80 not in graph


if __name__ == "__main__":
    run_suite(
        "grbench protocol",
        [
            ("flatten", test_flatten_keeps_names_and_counts_dangling_ids),
            ("arms", test_text_context_has_names_and_graph_context_has_the_edge),
            ("budget", test_budget_stops_before_a_long_neighbor_list),
        ],
    )
