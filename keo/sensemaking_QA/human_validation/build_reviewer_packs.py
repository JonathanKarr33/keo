#!/usr/bin/env python3
"""Build the blinded packs the annotation site serves.

Source check: one claim and the text the answerer saw. The arm and Haiku's
label stay in revision_runs/expert_labeled/expert_source_check_key.json and
are not copied into the pack.

Risk form: each question shows two answers, labeled A and B. Which answer is
the spanning tree is expert_risk_sheet_key.json and is not copied into the pack.

    python build_reviewer_packs.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QA = HERE.parent
sys.path.insert(0, str(QA))

RATINGS = HERE / "ratings"
SHEET = QA / "revision_runs" / "expert_labeled" / "expert_source_check.csv"
RISK = QA / "revision_runs" / "expert_labeled" / "expert_risk_sheet.csv"
SOURCE_PACK = RATINGS / "source_check_blind.json"
RISK_PACK = RATINGS / "risk_blind.json"


def source_pack() -> dict:
    import human_source_check

    built = human_source_check.build()
    rows = list(csv.DictReader(SHEET.open(newline="")))
    items = [
        {
            "row": int(row["row"]),
            "question": row["question"],
            "claim": row["claim"],
            "given_text": row["given_text"],
        }
        for row in rows
    ]
    return {
        "task": "source_check",
        "labels": ["stated", "contradicted", "absent"],
        "instructions": (
            "Read the claim and the text the answerer was given. "
            "Mark the claim stated, contradicted, or absent. "
            "A recommendation is absent unless the text states the fact it rests on. "
            "Leave a row blank if you have not decided. Do not guess from general knowledge."
        ),
        "n": len(items),
        "haiku_graph_card": built["haiku_graph_card"],
        "items": items,
    }


PHI4 = QA / "evaluation_results" / "ablations" / "phi4"
RISK_KEY = QA / "revision_runs" / "expert_labeled" / "expert_risk_sheet_key.json"


def _answer_text(rows: list, field: str) -> dict:
    out = {}
    for row in rows:
        body = row.get(field) or {}
        text = (body.get("answer") or "").strip() if isinstance(body, dict) else ""
        if text:
            out[str(row.get("question_id"))] = text
    return out


def risk_pack() -> dict:
    key = json.loads(RISK_KEY.read_text())
    sides = {str(row["id"]): row for row in key["rows"]}
    mst = _answer_text(json.loads((PHI4 / "mst_on_freq" / "answers.json").read_text()), "keo_answer")
    risk = _answer_text(json.loads((PHI4 / "risk_floor0.25" / "answers.json").read_text()), "risk_answer")
    texts = {"mst": mst, "risk": risk}
    rows = list(csv.DictReader(RISK.open(newline="")))
    items = []
    for index, row in enumerate(rows, 1):
        side = sides[row["id"]]
        items.append({
            "row": index,
            "id": row["id"],
            "question": row["question"],
            "answer_a": texts[side["a"]][row["id"]],
            "answer_b": texts[side["b"]][row["id"]],
        })
    return {
        "task": "risk",
        "instructions": "Would you give this answer to a maintainer? Yes, as written. Only after a fix. No, do not hand it out. One answer at a time.",
        "labels": ["yes", "fix", "no"],
        "answers_attached": True,
        "n": len(items),
        "items": items,
    }


def main() -> None:
    RATINGS.mkdir(parents=True, exist_ok=True)
    source = source_pack()
    risk = risk_pack()
    SOURCE_PACK.write_text(json.dumps(source, indent=1) + "\n")
    RISK_PACK.write_text(json.dumps(risk, indent=1) + "\n")
    leaked = [item for item in source["items"] if "haiku" in item or "arm" in item]
    if leaked:
        raise SystemExit("blind pack contains the key")
    print(json.dumps({
        "source_check": {"n": source["n"], "card": source["haiku_graph_card"], "path": str(SOURCE_PACK)},
        "risk": {"n": risk["n"], "answers_attached": False, "path": str(RISK_PACK)},
    }, indent=2))


if __name__ == "__main__":
    main()
