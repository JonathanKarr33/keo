#!/usr/bin/env python3
"""Paired holistic scores for the revision arms.

Reads the latest global-sensemaking evaluation in each arm/judge directory.
The item score is the mean of the five holistic criteria. A paired difference
is the mean of (arm minus reference) on question ids both files scored.

Sonnet directories are included when their evaluation file exists and skipped
when it does not, so this can run while that judge is still writing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

from revision_protocol import select_judge_disagreements

CRITERIA = (
    "global_perspective",
    "theme_identification",
    "synthesis_quality",
    "strategic_value",
    "pattern_recognition",
)

# arm name -> directory under the revision-runs root
ARMS = {
    "labeled": "phi4_labeled",
    "stripped": "phi4_stripped",
    "shuffled": "phi4_shuffled",
    "shuffle_s13": "phi4_labeled_shuffle",
    "shuffle_s29": "phi4_labeled_shuffle_s29",
    "shuffle_s47": "phi4_labeled_shuffle_s47",
    "closed_book": "phi4_closed_book",
}

PAIRS = (
    ("stripped", "labeled"),
    ("shuffled", "labeled"),
    ("shuffle_s13", "labeled"),
    ("shuffle_s29", "labeled"),
    ("shuffle_s47", "labeled"),
    ("closed_book", "labeled"),
)


def item_score(metrics: Mapping[str, Any]) -> Optional[float]:
    """Mean of the five holistic criteria. Missing criteria make the item unusable."""
    values = []
    for name in CRITERIA:
        raw = metrics.get(name)
        if raw is None or raw == "":
            return None
        values.append(float(raw))
    return sum(values) / len(values)


def scores_by_question(evaluation: Mapping[str, Any]) -> Dict[str, float]:
    """One overall score per question id, across every method arm in the file."""
    found: Dict[str, float] = {}
    by_method = evaluation.get("by_method") or {}
    for payload in by_method.values():
        if not isinstance(payload, Mapping):
            continue
        for row in payload.get("individual_evaluations") or []:
            if not isinstance(row, Mapping):
                continue
            qid = str(row.get("question_id") or "")
            score = item_score(row.get("global_metrics") or {})
            if qid and score is not None:
                found[qid] = score
    return found


def paired_delta(left: Mapping[str, float], right: Mapping[str, float]) -> Dict[str, Any]:
    """Mean of left minus right on the shared question ids."""
    shared = sorted(set(left) & set(right))
    deltas = [left[qid] - right[qid] for qid in shared]
    return {
        "n": len(shared),
        "mean_left": (sum(left[qid] for qid in shared) / len(shared)) if shared else None,
        "mean_right": (sum(right[qid] for qid in shared) / len(shared)) if shared else None,
        "mean_delta": (sum(deltas) / len(deltas)) if deltas else None,
    }


def latest_evaluation(directory: str) -> Optional[str]:
    paths = glob.glob(os.path.join(directory, "global_sensemaking_evaluation_*.json"))
    paths = [p for p in paths if not p.endswith("_judge_meta.json")]
    if not paths:
        return None
    return max(paths, key=os.path.getmtime)


def collect(root: str) -> Dict[str, Any]:
    """Load every finished arm/judge file under ``root`` and pair the arms."""
    judges: Dict[str, Dict[str, Dict[str, float]]] = {}
    files: Dict[str, str] = {}
    for arm, dirname in ARMS.items():
        arm_dir = os.path.join(root, dirname)
        if not os.path.isdir(arm_dir):
            continue
        for judge in sorted(os.listdir(arm_dir)):
            path = latest_evaluation(os.path.join(arm_dir, judge))
            if path is None:
                continue
            with open(path, encoding="utf-8") as handle:
                scores = scores_by_question(json.load(handle))
            if not scores:
                continue
            judges.setdefault(judge, {})[arm] = scores
            files[f"{arm}/{judge}"] = path

    report: Dict[str, Any] = {"files": files, "judges": {}}
    for judge, arms in judges.items():
        block: Dict[str, Any] = {
            "means": {
                arm: sum(scores.values()) / len(scores)
                for arm, scores in arms.items()
            },
            "n": {arm: len(scores) for arm, scores in arms.items()},
            "pairs": {},
        }
        for left, right in PAIRS:
            if left in arms and right in arms:
                block["pairs"][f"{left}_minus_{right}"] = paired_delta(arms[left], arms[right])
        report["judges"][judge] = block
    return report


def judge_rows(
    questions: Sequence[Mapping[str, Any]],
    left_name: str,
    left_scores: Mapping[str, float],
    right_name: str,
    right_scores: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """Rows shaped for ``select_judge_disagreements``."""
    rows = []
    for question in questions:
        qid = str(question.get("id") or "")
        if qid not in left_scores or qid not in right_scores:
            continue
        rows.append({
            "id": qid,
            "question": question.get("question", ""),
            "judges": {
                left_name: left_scores[qid],
                right_name: right_scores[qid],
            },
        })
    return rows


def write_expert_sheets(
    questions: Sequence[Mapping[str, Any]],
    disagreements: Sequence[Mapping[str, Any]],
    out_dir: str,
) -> None:
    """Blank risk sheet for every question, plus the disagreement queue."""
    os.makedirs(out_dir, exist_ok=True)
    risk_path = os.path.join(out_dir, "expert_risk_sheet.csv")
    with open(risk_path, "w") as handle:
        handle.write("id,question,required_risk,answer_covers_it,irrelevant_warning\n")
        for row in questions:
            question = str(row.get("question", "")).replace('"', "'")
            handle.write(f'{row.get("id")},"{question}",,,\n')
    queue_path = os.path.join(out_dir, "expert_disagreement_sheet.csv")
    with open(queue_path, "w") as handle:
        handle.write("id,question,score_a,score_b,gap,prefer\n")
        for row in disagreements:
            question = str(row.get("question", "")).replace('"', "'")
            handle.write(
                f'{row.get("id")},"{question}",{row.get("score_a")},'
                f'{row.get("score_b")},{row.get("gap")},\n'
            )


def format_report(report: Mapping[str, Any]) -> str:
    lines = []
    for judge, block in report.get("judges", {}).items():
        lines.append(judge)
        for arm, mean in block["means"].items():
            lines.append(f"  {arm}: {mean:.3f} (n={block['n'][arm]})")
        for name, row in block["pairs"].items():
            delta = row["mean_delta"]
            shown = "n/a" if delta is None else f"{delta:+.3f}"
            lines.append(f"  {name}: {shown} (n={row['n']})")
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired scores across revision arms and judges.")
    parser.add_argument("--root", default="revision_runs")
    parser.add_argument("--out", default=None, help="Write the JSON report here.")
    parser.add_argument("--questions", default=None)
    parser.add_argument("--expert-dir", default=None)
    parser.add_argument("--judge-a", default="haiku")
    parser.add_argument("--judge-b", default="sonnet")
    parser.add_argument("--arm", default="labeled")
    parser.add_argument("--min-gap", type=float, default=0.5)
    args = parser.parse_args()
    report = collect(args.root)
    if args.expert_dir:
        if not args.questions:
            raise SystemExit("--expert-dir needs --questions")
        left_path = latest_evaluation(os.path.join(args.root, ARMS[args.arm], args.judge_a))
        right_path = latest_evaluation(os.path.join(args.root, ARMS[args.arm], args.judge_b))
        if left_path is None or right_path is None:
            raise SystemExit(f"need both {args.judge_a} and {args.judge_b} evaluations for {args.arm}")
        left_scores = scores_by_question(json.load(open(left_path)))
        right_scores = scores_by_question(json.load(open(right_path)))
        questions = json.load(open(args.questions))
        rows = judge_rows(questions, args.judge_a, left_scores, args.judge_b, right_scores)
        disagreements = select_judge_disagreements(rows, args.judge_a, args.judge_b, args.min_gap)
        write_expert_sheets(questions, disagreements, args.expert_dir)
        print(f"expert sheets: {len(disagreements)} disagreements in {args.expert_dir}")
    text = format_report(report)
    print(text, end="")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
