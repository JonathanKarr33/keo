#!/usr/bin/env python3
"""Where do the unsupported claims come from?

For each factual claim the given text does not support (entailment model below
0.5 against the full prompt or the chunk window), ask whether the same model's
closed-book answer to the same question entails it. Control: the closed-book
answer to a different question (a fixed derangement, seed 13). A claim that
the closed-book answer to its own question entails, more often than one to an
unrelated question, is a claim the model would have made without retrieval.

The entailment model accepts some generic claims from unrelated text, which is
why the mismatched-question control is reported next to every rate.

Unsupported claims come from the entailment model by default, or from a judge's
full-prompt labels when a judge directory is given.

    python closed_book_origin.py e4b
    python closed_book_origin.py e4b qwen_qwen4-max
    python closed_book_origin.py phi4 qwen_qwen4-max
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

from claim_support_rebuild import bootstrap_diff
from nli_source_check import Entailer

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
CLOSED = {"e4b": RUNS / "e4b_closed_book" / "answers.json", "phi4": RUNS / "phi4_closed_book" / "answers.json"}
CUT = 0.5


def closed_book(stack: str) -> Dict[str, str]:
    out = {}
    for row in json.loads(CLOSED[stack].read_text()):
        payload = row.get("vanilla_answer")
        if isinstance(payload, dict) and payload.get("answer"):
            out[row["question_id"]] = payload["answer"]
    return out


def derangement(ids: List[str], seed: int = 13) -> Dict[str, str]:
    rng = random.Random(seed)
    other = ids[:]
    while True:
        rng.shuffle(other)
        if all(a != b for a, b in zip(ids, other)):
            return dict(zip(ids, other))


def judge_unsupported(stack: str, judge: str) -> Dict[str, List[Dict]]:
    root = RUNS / "grounded_sourcecard" / judge / stack
    out = {}
    for arm, field in (("graph", "keo_full_answer"), ("chunks", "chunk_tok_answer")):
        rows = []
        for item in json.loads((root / f"{field}.json").read_text())["items"]:
            for c in item.get("claims") or []:
                if c.get("label") in ("not_in_source", "contradicted"):
                    rows.append({"question_id": item["question_id"], "text": c["text"]})
        out[arm] = rows
    return out


def unsupported_claims(stack: str, judge: str = "") -> Dict[str, List[Dict]]:
    if judge:
        return judge_unsupported(stack, judge)
    if stack == "e4b":
        nli = json.loads((RUNS / "nli_source_check_claims.json").read_text())
        return {
            "graph": [c for c in nli["graph_full"] if c["p_entail"] < CUT],
            "chunks": [c for c in nli["chunks"] if c["p_entail"] < CUT],
        }
    path = RUNS / f"nli_source_check_claims_{stack}.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run the entailment check for {stack} first")
    nli = json.loads(path.read_text())
    return {
        "graph": [c for c in nli["graph_full"] if c["p_entail"] < CUT],
        "chunks": [c for c in nli["chunks"] if c["p_entail"] < CUT],
    }


def main() -> None:
    stack = sys.argv[1] if len(sys.argv) > 1 else "e4b"
    judge = sys.argv[2] if len(sys.argv) > 2 else ""
    answers = closed_book(stack)
    ids = sorted(answers)
    swap = derangement(ids)
    nli = Entailer()
    claims = unsupported_claims(stack, judge)

    result = {
        "stack": stack,
        "unsupported_from": judge or "entailment model against the full prompt",
        "threshold": CUT,
        "n_closed_book_answers": len(ids),
        "arms": {},
    }
    tables = {}
    for arm, rows in claims.items():
        by_q: Dict[str, List[Dict]] = {}
        for c in rows:
            if c["question_id"] in answers:
                by_q.setdefault(c["question_id"], []).append(c)
        own: Dict[str, List[int]] = {}
        other: Dict[str, List[int]] = {}
        for qid, group in by_q.items():
            texts = [c["text"] for c in group]
            own[qid] = [int(p >= CUT) for p in nli.score(answers[qid], texts)]
            other[qid] = [int(p >= CUT) for p in nli.score(answers[swap[qid]], texts)]
        tables[arm] = (own, other)

        def rate(t):
            n = sum(len(v) for v in t.values())
            return round(sum(sum(v) for v in t.values()) / n, 3) if n else None

        result["arms"][arm] = {
            "n_unsupported_claims": sum(len(v) for v in own.values()),
            "in_own_closed_book": rate(own),
            "in_other_question_closed_book": rate(other),
            "own_minus_other": bootstrap_diff(other, own),
        }
    result["graph_minus_chunks_in_own_closed_book"] = bootstrap_diff(tables["chunks"][0], tables["graph"][0])
    out = RUNS / f"closed_book_origin_{stack}{'_' + judge if judge else ''}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
