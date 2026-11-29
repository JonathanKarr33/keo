#!/usr/bin/env python3
"""Offline check that the revision-run preparer writes a paired graph and the queues."""

from __future__ import annotations

import json
import os
import sys
import tempfile

import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from offline_harness import run_suite  # noqa: E402
from prepare_revision_runs import prepare  # noqa: E402


def _fixture(root: str) -> str:
    g = nx.DiGraph()
    g.add_edge(
        "engine quit",
        "fuel sumps",
        relation="caused_by",
        weight=4,
        record="fuel sumps frozen and the engine quit",
    )
    g.add_edge("fuel sumps", "gear collapse", relation="related_to", weight=1, record_id="r2")
    path = os.path.join(root, "graph.gml")
    nx.write_gml(g, path)
    with open(os.path.join(root, "records.json"), "w") as f:
        json.dump([{"id": "r2", "text": "the fuel sumps were inspected"}], f)
    with open(os.path.join(root, "scores.json"), "w") as f:
        json.dump([
            {"id": "q1", "question": "Winter failures?", "judges": {"haiku": 2.0, "sonnet": 4.0}},
            {"id": "q2", "question": "Hydraulic leaks?", "judges": {"haiku": 3.0, "sonnet": 3.1}},
        ], f)
    with open(os.path.join(root, "questions.json"), "w") as f:
        json.dump([{"id": "q1", "question": "Winter failures?"}], f)
    with open(os.path.join(root, "closed.json"), "w") as f:
        json.dump([{"id": "q1", "answer": "Ice in the fuel."}], f)
    return path


def test_prepare_writes_paired_graph_and_queues():
    with tempfile.TemporaryDirectory() as root:
        graph = _fixture(root)
        out = os.path.join(root, "out")
        summary = prepare(
            graph_path=graph,
            out_dir=out,
            records_path=os.path.join(root, "records.json"),
            judge_scores_path=os.path.join(root, "scores.json"),
            closed_book_path=os.path.join(root, "closed.json"),
            questions_path=os.path.join(root, "questions.json"),
        )
        assert summary["identity"]["same_endpoints"]
        assert summary["identity"]["n_labeled_before"] == 1
        assert summary["support_rate"] == 0.5
        assert summary["n_disagreements"] == 1
        assert summary["n_closed_book_records"] == 1
        stripped = nx.read_gml(summary["stripped_graph"])
        assert stripped["engine quit"]["fuel sumps"]["relation"] == "related_to"
        assert nx.read_gml(graph)["engine quit"]["fuel sumps"]["relation"] == "caused_by"
        commands = open(os.path.join(out, "commands.sh")).read()
        assert "graph_relations_stripped.gml" in commands
        assert "graph_supported.gml" in commands
        assert "--method keo_shuf" in commands
        assert "--questions-file" in commands
        assert "--answers-file" in commands
        assert "--provider openai" in commands
        assert "--judge-style" not in commands
        supported_g = nx.read_gml(os.path.join(out, "graph_supported.gml"))
        assert supported_g.number_of_edges() == 1
        assert "expert_risk_sheet.csv" in os.listdir(out)
        judge = json.load(open(os.path.join(out, "answers_closed_book_judge.json")))
        assert judge[0]["method"] == "closed_book"
        assert judge[0]["context"] == ""
    print("  preparer: stripped graph, support 0.5, one disagreement, one closed-book record")


if __name__ == "__main__":
    run_suite("prepare revision runs", [
        ("paired artifacts", test_prepare_writes_paired_graph_and_queues),
    ])
