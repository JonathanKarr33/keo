#!/usr/bin/env python3
"""Prepare the review-response runs. Does not call an answerer or a judge.

Writes the artifacts those runs need, and a command list that uses the
existing generators:

- a relation-stripped copy of one graph (same endpoints and weights)
- edge-support counts when each edge carries source text, or a record id
  that matches a records file
- a disagreement queue from an existing two-judge score file
- closed-book answer records in the shape the holistic judge already scores
- shell commands for the paired generation (original graph vs stripped graph),
  the closed-book judge pass, and a third judge family on the same files

Usage:
  python prepare_revision_runs.py \\
    --graph ../kg/output/knowledge_graph.gml \\
    --records records.json \\
    --judge-scores judge_scores.json \\
    --closed-book-answers closed_book.json \\
    --questions questions.json \\
    --out-dir revision_runs
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional

import networkx as nx

from revision_protocol import (
    closed_book_judge_record,
    copy_with_relations_stripped,
    select_judge_disagreements,
    support_rate,
    supported_subgraph,
)


def _load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def _write_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def _record_lookup(records: Any) -> Dict[str, str]:
    """Map a record id to its narrative. Accepts a list or an id-keyed dict."""
    lookup: Dict[str, str] = {}
    if isinstance(records, dict):
        for key, value in records.items():
            if isinstance(value, str):
                lookup[str(key)] = value
            elif isinstance(value, dict):
                text = value.get("text") or value.get("narrative") or value.get("record") or ""
                lookup[str(value.get("id", key))] = str(text)
        return lookup
    if isinstance(records, list):
        for row in records:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("id") or row.get("record_id") or row.get("c5_unique_id") or "")
            text = row.get("text") or row.get("narrative") or row.get("record") or row.get("description") or ""
            if rid:
                lookup[rid] = str(text)
    return lookup


def edges_for_support(graph: nx.Graph, records: Optional[Mapping[str, str]]) -> List[Dict[str, str]]:
    """One dict per edge. Source text comes from the edge, else from ``records``."""
    rows = []
    for u, v, data in graph.edges(data=True):
        text = str(data.get("record") or data.get("source_text") or data.get("narrative") or "")
        if not text and records:
            rid = str(data.get("record_id") or data.get("incident_id") or data.get("source_id") or "")
            text = records.get(rid, "")
        relation = str(
            data.get("relation") or data.get("relationship") or data.get("label") or data.get("type") or ""
        )
        rows.append({"head": str(u), "tail": str(v), "relation": relation, "record": text})
    return rows


def graph_identity(original: nx.Graph, stripped: nx.Graph) -> Dict[str, Any]:
    return {
        "same_nodes": set(original.nodes()) == set(stripped.nodes()),
        "same_endpoints": set(map(tuple, original.edges())) == set(map(tuple, stripped.edges())),
        "n_nodes": original.number_of_nodes(),
        "n_edges": original.number_of_edges(),
        "n_labeled_before": sum(
            1
            for _, _, data in original.edges(data=True)
            if str(data.get("relation") or data.get("relationship") or data.get("label") or "")
            not in ("", "related_to")
        ),
    }


def build_commands(
    *,
    questions: str,
    original_graph: str,
    stripped_graph: str,
    supported_graph: str,
    out_dir: str,
    answer_model: str,
    base_url: str,
) -> str:
    """Commands for the runs this script does not execute.

    Flags match generate_ablation_answers.py and run_evaluation.py.
    Judge calls use the holistic prompt inside the evaluator. There is no
    --judge-style switch.
    """
    common = (
        f"--question-files {questions} --provider local --base-url {base_url} "
        f"--answer-model {answer_model} --embedding-backend local --use-mst"
    )

    def gen(method: str, graph: str, name: str) -> List[str]:
        kg = f" \\\n  --kg-path {graph}" if method != "vanilla" else ""
        return [
            f"python generate_ablation_answers.py {common}{kg} \\",
            f"  --method {method} \\",
            f"  --output-file {out_dir}/{name}.json",
        ]

    def judge(answers: str, dest: str, provider: str, final: bool) -> str:
        flag = " --final" if final else ""
        return (
            f"python run_evaluation.py --questions-file {questions} "
            f"--answers-file {out_dir}/{answers}.json --output-dir {out_dir}/{dest} "
            f"--provider {provider}{flag}"
        )

    lines = [
        "#!/bin/sh",
        "set -e",
        "# Generated by prepare_revision_runs.py. Review paths, then run.",
        "# Paired arms: same questions and endpoints; labels present vs removed.",
        *gen("keo", original_graph, "answers_labeled"),
        *gen("keo", stripped_graph, "answers_stripped"),
        "# Shuffle on the strictly supported subgraph (names kept, pairings destroyed).",
        *gen("keo_shuf", supported_graph, "answers_shuffled_supported"),
        *gen("keo", supported_graph, "answers_supported"),
        "# Closed-book arm. Then score it with the same rubric as the graph arms.",
        *gen("vanilla", "", "answers_closed_book"),
        "# Haiku, then Sonnet (--final), then a GPT-family judge on the same files.",
        judge("answers_labeled", "judge_labeled_haiku", "anthropic", False),
        judge("answers_stripped", "judge_stripped_haiku", "anthropic", False),
        judge("answers_labeled", "judge_labeled_sonnet", "anthropic", True),
        judge("answers_stripped", "judge_stripped_sonnet", "anthropic", True),
        judge("answers_closed_book", "judge_closed_book_haiku", "anthropic", False),
        judge("answers_labeled", "judge_labeled_gpt", "openai", False),
        judge("answers_stripped", "judge_stripped_gpt", "openai", False),
    ]
    return "\n".join(lines) + "\n"


def prepare(
    *,
    graph_path: str,
    out_dir: str,
    records_path: Optional[str] = None,
    judge_scores_path: Optional[str] = None,
    judge_a: str = "haiku",
    judge_b: str = "sonnet",
    min_gap: float = 0.5,
    closed_book_path: Optional[str] = None,
    questions_path: Optional[str] = None,
    answer_model: str = "google/gemma-4-E4B",
    base_url: str = "http://127.0.0.1:8000/v1",
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    graph = nx.read_gml(graph_path)
    stripped = copy_with_relations_stripped(graph)
    stripped_path = os.path.join(out_dir, "graph_relations_stripped.gml")
    nx.write_gml(stripped, stripped_path)
    identity = graph_identity(graph, nx.read_gml(stripped_path))

    records = _record_lookup(_load_json(records_path)) if records_path else None
    supported = supported_subgraph(graph, records)
    supported_path = os.path.join(out_dir, "graph_supported.gml")
    nx.write_gml(supported, supported_path)
    edge_rows = edges_for_support(graph, records)
    with_text = [row for row in edge_rows if row["record"].strip()]
    support = support_rate(with_text) if with_text else {
        "n_edges": len(edge_rows),
        "n_supported": 0,
        "support_rate": None,
        "rows": [],
        "note": "No edge carried source text and no record id matched. Support was not estimated.",
    }
    if with_text:
        support["n_edges_in_graph"] = len(edge_rows)
        support["n_edges_with_text"] = len(with_text)
    _write_json(os.path.join(out_dir, "edge_support.json"), support)

    disagreements: List[Dict[str, Any]] = []
    if judge_scores_path:
        rows = _load_json(judge_scores_path)
        if isinstance(rows, dict):
            rows = rows.get("rows") or rows.get("questions") or []
        disagreements = select_judge_disagreements(rows, judge_a, judge_b, min_gap=min_gap)
        _write_json(os.path.join(out_dir, "expert_disagreement_queue.json"), disagreements)

    closed_book_records: List[Dict[str, Any]] = []
    if closed_book_path and questions_path:
        answers = _load_json(closed_book_path)
        questions = _load_json(questions_path)
        q_by_id = {}
        if isinstance(questions, list):
            for q in questions:
                if isinstance(q, dict):
                    q_by_id[str(q.get("id"))] = q
        answer_rows = answers if isinstance(answers, list) else answers.get("answers", [])
        for row in answer_rows:
            if not isinstance(row, dict):
                continue
            qid = str(row.get("id") or row.get("question_id") or "")
            question = q_by_id.get(qid, {"id": qid, "question": row.get("question", "")})
            text = row.get("answer") or (row.get("vanilla_answer") or {}).get("answer") or ""
            if text:
                closed_book_records.append(closed_book_judge_record(question, str(text)))
        _write_json(os.path.join(out_dir, "answers_closed_book_judge.json"), closed_book_records)

    if disagreements:
        sheet = os.path.join(out_dir, "expert_disagreement_sheet.csv")
        with open(sheet, "w") as f:
            f.write("id,question,score_a,score_b,gap,prefer\n")
            for row in disagreements:
                question = str(row["question"]).replace('"', "'")
                f.write(
                    f'{row["id"]},"{question}",{row["score_a"]},{row["score_b"]},{row["gap"]},\n'
                )
    risk_sheet = os.path.join(out_dir, "expert_risk_sheet.csv")
    with open(risk_sheet, "w") as f:
        f.write("id,question,required_risk,answer_covers_it,irrelevant_warning\n")
        source = []
        if questions_path:
            loaded = _load_json(questions_path)
            source = loaded if isinstance(loaded, list) else []
        for row in source:
            if not isinstance(row, dict):
                continue
            question = str(row.get("question", "")).replace('"', "'")
            f.write(f'{row.get("id")},"{question}",,,\n')

    questions_arg = questions_path or "questions.json"
    commands = build_commands(
        questions=questions_arg,
        original_graph=graph_path,
        stripped_graph=stripped_path,
        supported_graph=supported_path,
        out_dir=out_dir,
        answer_model=answer_model,
        base_url=base_url,
    )
    commands_path = os.path.join(out_dir, "commands.sh")
    with open(commands_path, "w") as f:
        f.write(commands)

    summary = {
        "stripped_graph": stripped_path,
        "identity": identity,
        "support_rate": support.get("support_rate"),
        "n_edges_with_text": support.get("n_edges_with_text", 0),
        "n_disagreements": len(disagreements),
        "n_closed_book_records": len(closed_book_records),
        "n_supported_edges": supported.number_of_edges(),
        "commands": commands_path,
        "labeled_edges_before": identity["n_labeled_before"],
    }
    _write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare revision-response experiment artifacts.")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--records", default=None)
    parser.add_argument("--judge-scores", default=None)
    parser.add_argument("--judge-a", default="haiku")
    parser.add_argument("--judge-b", default="sonnet")
    parser.add_argument("--min-gap", type=float, default=0.5)
    parser.add_argument("--closed-book-answers", default=None)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--answer-model", default="google/gemma-4-E4B")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    summary = prepare(
        graph_path=args.graph,
        out_dir=args.out_dir,
        records_path=args.records,
        judge_scores_path=args.judge_scores,
        judge_a=args.judge_a,
        judge_b=args.judge_b,
        min_gap=args.min_gap,
        closed_book_path=args.closed_book_answers,
        questions_path=args.questions,
        answer_model=args.answer_model,
        base_url=args.base_url,
    )
    print(json.dumps({k: summary[k] for k in summary if k != "identity"}, indent=2))
    print("identity:", json.dumps(summary["identity"]))


if __name__ == "__main__":
    main()
