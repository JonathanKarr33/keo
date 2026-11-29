#!/usr/bin/env python3
"""Load GraphRAG-Bench or GRBench and score predictions already on disk.

This does not install GraphRAG or LightRAG, and it does not download their
corpora. It turns their public question files into the question JSON KEO
already reads, and it scores a predictions file with ROUGE-L against the
gold answer. A missing external system is reported as not installed.

GraphRAG-Bench item (novel / medical JSON):
  id, question, answer, question_type, evidence
GRBench item:
  qid, question, answer, level

Predictions are a JSON list of {id, generated_answer} or {id, answer}.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


def _tokens(text: str) -> List[str]:
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text or "").split() if t]


def rouge_l(prediction: str, gold: str) -> float:
    """Longest-common-subsequence F1. Zero when either side is empty."""
    pred = _tokens(prediction)
    ref = _tokens(gold)
    if not pred or not ref:
        return 0.0
    prev = [0] * (len(ref) + 1)
    for tok in pred:
        cur = [0]
        for j, rtok in enumerate(ref, start=1):
            cur.append(prev[j - 1] + 1 if tok == rtok else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    prec = lcs / len(pred)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def _as_list(payload: Any) -> List[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, Mapping)]
    if isinstance(payload, dict):
        for key in ("questions", "data", "rows"):
            if isinstance(payload.get(key), list):
                return [row for row in payload[key] if isinstance(row, Mapping)]
    raise ValueError("benchmark file must be a list of question objects")


def detect_benchmark(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise ValueError("benchmark file is empty")
    sample = rows[0]
    if "question_type" in sample or "evidence" in sample:
        return "graphrag_bench"
    if "level" in sample or "qid" in sample:
        return "grbench"
    raise ValueError("unrecognized benchmark row; expected GraphRAG-Bench or GRBench fields")


def to_keo_question(row: Mapping[str, Any], benchmark: str) -> Dict[str, Any]:
    if benchmark == "graphrag_bench":
        qid = str(row.get("id") or "")
        qtype = str(row.get("question_type") or "")
        level = ""
    else:
        qid = str(row.get("qid") if row.get("qid") is not None else row.get("id") or "")
        qtype = ""
        level = str(row.get("level") or "")
    if not qid:
        raise ValueError("question row has no id")
    question = str(row.get("question") or row.get("Question") or "").strip()
    if not question:
        raise ValueError(f"{qid} has no question text")
    return {
        "id": qid,
        "question": question,
        "category": "global_sensemaking",
        "type": "global",
        "benchmark": benchmark,
        "question_type": qtype,
        "level": level,
        "gold_answer": str(row.get("answer") or row.get("Answer") or ""),
    }


def load_benchmark(path: str, limit: Optional[int] = None) -> Dict[str, Any]:
    with open(path) as handle:
        rows = _as_list(json.load(handle))
    kind = detect_benchmark(rows)
    if limit is not None:
        rows = rows[:limit]
    questions = [to_keo_question(row, kind) for row in rows]
    return {"benchmark": kind, "n": len(questions), "questions": questions}


def external_systems() -> Dict[str, bool]:
    """True only when that system's Python package can be imported."""
    found = {}
    for name in ("graphrag", "lightrag"):
        found[name] = importlib.util.find_spec(name) is not None or shutil.which(name) is not None
    return found


def score_predictions(
    questions: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    gold = {str(q["id"]): str(q.get("gold_answer") or "") for q in questions}
    by_id = {}
    for row in predictions:
        qid = str(row.get("id") or row.get("question_id") or "")
        text = row.get("generated_answer")
        if text is None:
            text = row.get("answer")
        if qid:
            by_id[qid] = str(text or "")
    scored = []
    missing = []
    for qid, ref in gold.items():
        if qid not in by_id:
            missing.append(qid)
            continue
        scored.append({"id": qid, "rouge_l": rouge_l(by_id[qid], ref)})
    mean = sum(row["rouge_l"] for row in scored) / len(scored) if scored else None
    return {
        "n_gold": len(gold),
        "n_scored": len(scored),
        "n_missing": len(missing),
        "rouge_l": mean,
        "rows": scored,
    }


def write_questions(bundle: Mapping[str, Any], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(bundle["questions"], handle, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize GraphRAG-Bench or GRBench and score predictions.")
    parser.add_argument("--benchmark-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--predictions", default=None, help="JSON list with id and generated_answer")
    args = parser.parse_args()
    bundle = load_benchmark(args.benchmark_file, args.limit)
    os.makedirs(args.out_dir, exist_ok=True)
    qpath = os.path.join(args.out_dir, "questions.json")
    write_questions(bundle, qpath)
    systems = external_systems()
    summary: Dict[str, Any] = {
        "benchmark": bundle["benchmark"],
        "n": bundle["n"],
        "questions": qpath,
        "external_systems": systems,
        "note": (
            "GraphRAG and LightRAG answers are not produced here. "
            "Generate them with those systems, then pass --predictions."
            if not all(systems.values())
            else "External packages were found. This runner still only normalizes and scores."
        ),
    }
    if args.predictions:
        with open(args.predictions) as handle:
            preds = _as_list(json.load(handle))
        summary["score"] = score_predictions(bundle["questions"], preds)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps({k: summary[k] for k in summary if k != "score"}, indent=2))
    if "score" in summary:
        print("rouge_l", summary["score"]["rouge_l"], "scored", summary["score"]["n_scored"])


if __name__ == "__main__":
    main()
