#!/usr/bin/env python3
"""Score GraphRAG-Bench medical answers with the medical reference rubric.

The aviation holistic prompt is not used. Each item is the question, the
candidate answer, and the benchmark reference answer. Haiku and Sonnet are
separate output directories and are not started by this script together.

A finished stack is one JSON file whose by_method arms are the retrieval
conditions. Those scores are not aviation holistic scores.
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from evaluator import (
    ALLOW_JUDGE_IMPUTATION,
    SensemakingEvaluator,
    parse_criterion_scores,
)
from revision_protocol import MEDICAL_CRITERIA, empty_medical_scores, medical_judge_messages

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "revision_runs" / "graphrag_bench"
OUT = ROOT / "revision_runs" / "medical_judge"

# Retrieval conditions already scored with ROUGE-L. Not the official programs.
STACKS = {
    "luna_edges": ("protocol_edges", ("text", "graph", "graph_shuffled")),
    "phi4_edges": ("protocol_edges_phi4", ("text", "graph", "graph_shuffled")),
    "g31b_edges": ("protocol_edges_g31b", ("text", "graph", "graph_shuffled")),
    "luna_lightrag": ("lightrag", ("low", "high", "hybrid", "hybrid_shuffled")),
    "phi4_lightrag": ("lightrag_phi4", ("low", "high", "hybrid", "hybrid_shuffled")),
    "g31b_lightrag": ("lightrag_g31b", ("low", "high", "hybrid", "hybrid_shuffled")),
}


def load_arm(folder: str, arm: str) -> List[dict]:
    path = BENCH / folder / f"{arm}.json"
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{path} has no answer rows")
    return rows


def score_row(evaluator: SensemakingEvaluator, row: dict) -> dict:
    if not str(row.get("generated_answer") or "").strip():
        return {
            "question_id": row.get("id"),
            "question_type": row.get("question_type"),
            "global_metrics": empty_medical_scores(),
            "evaluation_text": "Empty candidate. Anchors applied with no model call.",
            "evaluator_model": evaluator.model,
            "empty_candidate": True,
        }
    messages = medical_judge_messages(
        str(row.get("question") or ""),
        str(row.get("generated_answer") or ""),
        str(row.get("gold_answer") or ""),
    )
    text = evaluator._create_chat_completion(messages, max_tokens=700, temperature=0.0)
    parsed, report = parse_criterion_scores(text, list(MEDICAL_CRITERIA))
    missing = [name for name in MEDICAL_CRITERIA if name not in parsed]
    if missing and not ALLOW_JUDGE_IMPUTATION:
        raise RuntimeError(f"{row.get('id')} missing scores {missing}: {text[:400]}")
    metrics = {name.lower(): float(parsed[name]) for name in MEDICAL_CRITERIA if name in parsed}
    return {
        "question_id": row.get("id"),
        "question_type": row.get("question_type"),
        "global_metrics": metrics,
        "evaluation_text": text,
        "evaluator_model": evaluator.model,
        "parse_report": report,
    }


def arm_summary(rows: List[dict]) -> dict:
    totals = {name.lower(): 0.0 for name in MEDICAL_CRITERIA}
    n = 0
    for row in rows:
        metrics = row.get("global_metrics") or {}
        if any(name.lower() not in metrics for name in MEDICAL_CRITERIA):
            continue
        n += 1
        for name in MEDICAL_CRITERIA:
            totals[name.lower()] += float(metrics[name.lower()])
    means = {key: (value / n if n else 0.0) for key, value in totals.items()}
    means["overall"] = sum(means[name.lower()] for name in MEDICAL_CRITERIA) / len(MEDICAL_CRITERIA)
    means["total_evaluated"] = n
    return means


def checkpoint_path(out_dir: Path) -> Path:
    return out_dir / "medical_judge_checkpoint.json"


def load_checkpoint(out_dir: Path) -> dict:
    path = checkpoint_path(out_dir)
    if not path.is_file():
        return {"by_method": {}}
    return json.loads(path.read_text())


def save_checkpoint(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path(out_dir).write_text(json.dumps(payload, indent=2) + "\n")


def score_stack(evaluator: SensemakingEvaluator, stack: str, limit: int | None) -> Path:
    folder, arms = STACKS[stack]
    out_dir = OUT / evaluator.model / stack
    saved = load_checkpoint(out_dir)
    by_method = saved.setdefault("by_method", {})
    for arm in arms:
        rows = load_arm(folder, arm)
        if limit is not None:
            rows = rows[:limit]
        done = {
            str(item.get("question_id")): item
            for item in (by_method.get(arm) or {}).get("individual_evaluations") or []
            if item.get("question_id") and not item.get("error")
        }
        pending = [row for row in rows if str(row.get("id")) not in done]
        print(f"{stack} {arm}: {len(done)} kept, {len(pending)} remaining", flush=True)
        lock = threading.Lock()
        progress = {"n": len(done)}

        def on_item(_idx: int, scored: dict) -> None:
            with lock:
                done[str(scored["question_id"])] = scored
                ordered = [done[str(item.get("id"))] for item in rows if str(item.get("id")) in done]
                by_method[arm] = {
                    "rubric": "medical_reference",
                    "source": f"{folder}/{arm}.json",
                    "global_questions_evaluated": len(ordered),
                    "global_metrics": arm_summary(ordered),
                    "individual_evaluations": ordered,
                    "failed_question_ids": [],
                    "incomplete": len(ordered) < len(rows),
                    "expected_n": len(rows),
                }
                save_checkpoint(out_dir, saved)
                progress["n"] = len(ordered)
                if progress["n"] % 10 == 0 or progress["n"] == len(rows):
                    print(f"  {arm} {progress['n']}/{len(rows)}", flush=True)

        if pending:
            evaluator._map_judge_calls(pending, lambda row: score_row(evaluator, row), f"{stack} {arm}", on_item_done=on_item)
        block = by_method[arm]
        block["incomplete"] = block["global_questions_evaluated"] != block["expected_n"]
    complete = all(
        not by_method[arm].get("incomplete") and not by_method[arm].get("failed_question_ids")
        for arm in arms
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final = {
        "timestamp": stamp,
        "rubric": "medical_reference",
        "rubric_note": (
            "Coverage, consistency, directness, specificity, and restraint "
            "against the benchmark reference. Not the aviation holistic rubric."
        ),
        "by_method": {arm: by_method[arm] for arm in arms},
        "partial": not complete,
        "complete": complete,
        "evaluator_model": evaluator.model,
        "stack": stack,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"medical_judge_evaluation_{stamp}.json"
    if complete:
        dest.write_text(json.dumps(final, indent=2) + "\n")
        print(f"wrote {dest}", flush=True)
    else:
        print(f"{stack} incomplete; checkpoint kept at {checkpoint_path(out_dir)}", flush=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Medical reference judge for GraphRAG-Bench answers.")
    parser.add_argument("--judge", default="haiku", choices=["haiku", "sonnet"])
    parser.add_argument("--stack", action="append", default=[], choices=sorted(STACKS))
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N items of each arm.")
    args = parser.parse_args()
    model = "claude-haiku-4-5-20251001" if args.judge == "haiku" else "claude-sonnet-5"
    evaluator = SensemakingEvaluator(model=model, provider="claude_cli")
    stacks = args.stack or list(STACKS)
    for stack in stacks:
        score_stack(evaluator, stack, args.limit)


if __name__ == "__main__":
    main()
