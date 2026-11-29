#!/usr/bin/env python3
"""Blind pair pack for E4B questions where Haiku and Sonnet prefer opposite arms.

The arms are KEO and length-matched chunks on the published E4B answer file.
The item score is the mean of the five anchored holistic criteria. A question
is included when one judge scores KEO higher and the other scores the chunks
higher. Ties are left out. Judge scores stay in the key file, which the site
does not serve.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

CRITERIA = (
    "global_perspective",
    "theme_identification",
    "synthesis_quality",
    "strategic_value",
    "pattern_recognition",
)

ROOT = Path(__file__).resolve().parents[1]
E4B = ROOT / "revision_runs" / "anchored_rejudge" / "e4b"
QUESTIONS = ROOT / "revision_runs" / "haiku_e4b_keo" / "questions.json"
RATINGS = Path(__file__).resolve().parent / "ratings"


def _latest_eval(judge: str) -> dict:
    folder = E4B / judge
    paths = [
        p
        for p in folder.glob("global_sensemaking_evaluation_*.json")
        if "judge_meta" not in p.name
    ]
    if not paths:
        raise SystemExit(f"no evaluation in {folder}")
    data = json.loads(max(paths, key=lambda p: p.stat().st_mtime).read_text())
    if not data.get("complete"):
        raise SystemExit(f"{judge} evaluation is not complete")
    return data


def _scores(data: dict) -> dict:
    out = {}
    for method in ("keo", "chunk_tok"):
        block = data["by_method"][method]
        for row in block["individual_evaluations"]:
            metrics = row["global_metrics"]
            out.setdefault(row["question_id"], {})[method] = (
                sum(metrics[name] for name in CRITERIA) / 5
            )
    return out


def _answer(blob: dict) -> str:
    if not isinstance(blob, dict) or blob.get("error"):
        return ""
    return str(blob.get("answer") or "").strip()


def build(seed: int = 17) -> tuple:
    haiku = _scores(_latest_eval("haiku"))
    sonnet = _scores(_latest_eval("sonnet"))
    questions = {row["id"]: row["question"] for row in json.loads(QUESTIONS.read_text())}
    answers = {
        row["question_id"]: row
        for row in json.loads((E4B / "answers.json").read_text())
    }
    picked = []
    for qid in sorted(set(haiku) & set(sonnet)):
        h_gap = haiku[qid]["chunk_tok"] - haiku[qid]["keo"]
        s_gap = sonnet[qid]["chunk_tok"] - sonnet[qid]["keo"]
        if h_gap == 0 or s_gap == 0 or (h_gap > 0) == (s_gap > 0):
            continue
        picked.append((qid, h_gap, s_gap))
    picked.sort(key=lambda row: min(abs(row[1]), abs(row[2])), reverse=True)

    rng = random.Random(seed)
    blind_items = []
    key_items = []
    for qid, h_gap, s_gap in picked:
        row = answers[qid]
        keo = _answer(row.get("keo_answer"))
        chunks = _answer(row.get("chunk_tok_answer"))
        if not keo or not chunks:
            raise SystemExit(f"missing answer text for {qid}")
        if rng.randrange(2):
            left, right = "chunk_tok", "keo"
            left_text, right_text = chunks, keo
        else:
            left, right = "keo", "chunk_tok"
            left_text, right_text = keo, chunks
        blind_items.append({
            "item_id": qid,
            "question": questions[qid],
            "answer_left": left_text,
            "answer_right": right_text,
        })
        key_items.append({
            "item_id": qid,
            "left_system": left,
            "right_system": right,
            "haiku_keo": haiku[qid]["keo"],
            "haiku_chunk_tok": haiku[qid]["chunk_tok"],
            "sonnet_keo": sonnet[qid]["keo"],
            "sonnet_chunk_tok": sonnet[qid]["chunk_tok"],
            "haiku_chunk_minus_keo": h_gap,
            "sonnet_chunk_minus_keo": s_gap,
        })
    blind = {
        "batch_id": "e4b_disagreement",
        "role": "annotator",
        "n": len(blind_items),
        "seed": seed,
        "instructions": (
            "Prefer A, Prefer B, or Neither. The two answers were written for the "
            "same question. Do not look up which system wrote which side, and do "
            "not open the key file."
        ),
        "items": blind_items,
    }
    key = {
        "batch_id": "e4b_disagreement_key",
        "role": "scoring_key_not_for_annotators",
        "generator": "gemma-4-e4b",
        "rubric": "anchored holistic mean of five criteria",
        "contrast": "keo versus chunk_tok",
        "rule": "included when Haiku and Sonnet prefer opposite arms; ties excluded",
        "note": "Do not show this file to annotators.",
        "n": len(key_items),
        "items": key_items,
    }
    return blind, key


def main() -> None:
    blind, key = build()
    RATINGS.mkdir(parents=True, exist_ok=True)
    (RATINGS / "e4b_disagreement.json").write_text(json.dumps(blind, indent=2) + "\n")
    (RATINGS / "e4b_disagreement_key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(f"wrote {blind['n']} E4B disagreement pairs")


if __name__ == "__main__":
    main()
