#!/usr/bin/env python3
"""Score answers against the text their answerer saw (source-card rubric).

Jobs run in priority order and resume from saved scores, so a quota stop loses
nothing. Holistic scores are a different instrument and are not averaged in.

Aviation cards:
  chunk_tok_answer  recovered chunk text whose length matches the published count
  keo_answer        retained triples only (the original, partial card)
  keo_full_answer   triples + component summaries + retrieved records. E4B and
                    Phi-4 use the stored triples (no 50-triple cap was hit).
                    Gemma-4 31B uses the legacy rebuild, and only on questions
                    whose edges and length both match the published prompt.
  keo_shuf_answer, keo_norel_answer   stored triples

Medical cards (GraphRAG-Bench, 60 questions): text, graph, and rewired graph.
Every arm is chunk text, so each card is the whole context.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from evaluator import SensemakingEvaluator
from grounded_judge import judge_file

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "revision_runs"
MODEL = "claude-haiku-4-5-20251001"
OUT = RUNS / "grounded_sourcecard" / MODEL
INPUTS = RUNS / "grounded_sourcecard" / "inputs"

AVIATION_STACKS = ("e4b", "phi4", "g31b")
MEDICAL_STACKS = ("luna", "phi4", "g31b")
MEDICAL_ARMS = ("text_answer", "graph_answer", "graph_shuffled_answer")

JOBS = (
    [("aviation", "e4b", "keo_full_answer")]
    + [("aviation", s, f) for s in ("phi4", "g31b") for f in ("keo_full_answer", "chunk_tok_answer")]
    + [("medical", s, a) for s in MEDICAL_STACKS for a in MEDICAL_ARMS]
    + [("aviation", s, f) for s in ("phi4", "g31b") for f in ("keo_answer", "keo_shuf_answer", "keo_norel_answer")]
)


def prepare_aviation() -> None:
    cards = json.loads((RUNS / "chunk_cards.json").read_text())["stacks"]
    full = json.loads((RUNS / "full_graph_cards.json").read_text())["stacks"]
    legacy = json.loads((RUNS / "legacy_graph_cards.json").read_text())["stacks"]
    for stack in AVIATION_STACKS:
        rows = json.loads((RUNS / "anchored_rejudge" / stack / "answers.json").read_text())
        chunk_by_id = {c["question_id"]: c for c in cards[stack]["cards"] if c["length_matches_published"]}
        full_by_id = {c["question_id"]: c for c in full[stack]["cards"]}
        legacy_by_id = {c["question_id"]: c for c in legacy[stack]["cards"] if c["verified"]}
        prepared = []
        for row in rows:
            qid = row.get("question_id")
            item = {
                "question_id": qid,
                "question": row.get("question"),
                "question_type": row.get("question_type"),
                "question_category": row.get("question_category"),
            }
            for field in ("keo_answer", "chunk_tok_answer", "keo_shuf_answer", "keo_norel_answer"):
                payload = row.get(field)
                if not isinstance(payload, dict):
                    continue
                evidence = payload.get("evidence") or {}
                if field == "chunk_tok_answer":
                    card = chunk_by_id.get(qid)
                    evidence = {"chunks": [card["context"]]} if card else {}
                item[field] = {"answer": payload.get("answer") or "", "evidence": evidence}
            graph = row.get("keo_answer")
            if isinstance(graph, dict):
                triples = (graph.get("evidence") or {}).get("triples") or []
                evidence = {}
                if stack == "g31b":
                    card = legacy_by_id.get(qid)
                    if card:
                        evidence = {"chunks": [card["path"], card["community"], card["records"]]}
                elif len(triples) < 50 and qid in full_by_id:
                    card = full_by_id[qid]
                    evidence = {
                        "triples": triples,
                        "chunks": [part for part in (card["community"], card["records"]) if part],
                    }
                item["keo_full_answer"] = {"answer": graph.get("answer") or "", "evidence": evidence}
            prepared.append(item)
        INPUTS.mkdir(parents=True, exist_ok=True)
        (INPUTS / f"{stack}.json").write_text(json.dumps(prepared))


def prepare_medical() -> None:
    report = json.loads((RUNS / "medical_cards.json").read_text())
    for stack in MEDICAL_STACKS:
        rows = report["stacks"][stack]["rows"]
        INPUTS.mkdir(parents=True, exist_ok=True)
        (INPUTS / f"medical_{stack}.json").write_text(json.dumps(rows))


def main() -> None:
    prepare_aviation()
    prepare_medical()
    evaluator = SensemakingEvaluator(provider="claude_cli", model=MODEL, judge_grade="paper")
    for domain, stack, field in JOBS:
        name = stack if domain == "aviation" else f"medical_{stack}"
        output = OUT / name / f"{field}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        print(f"=== {name} {field} ===", flush=True)
        document = judge_file(
            str(INPUTS / f"{name}.json"),
            str(output),
            evaluator,
            field=field,
            sensemaking_only=(domain == "aviation"),
            domain=domain,
        )
        print(f"{name} {field} scored={document['n_scored']} no_source={document['n_no_source']}", flush=True)
    print("ALL_JOBS_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
