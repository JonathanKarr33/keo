#!/usr/bin/env python3
"""Recover the chunk text the published length-matched answers did not store.

Each published chunk_tok record keeps context_used, context_budget, and
chunks_retrieved, but not the chunk string. This reruns the local MiniLM
retriever at that stored budget and chunk count. A card is the published
window only when the recovered string has the same length as context_used.
No answer model is called.
"""

from __future__ import annotations

import json
from pathlib import Path

from answer_generator import SensemakingAnswerGenerator
from data_analyzer import AviationDataAnalyzer

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(__file__).resolve().parent / "revision_runs"
OUT = RUNS / "chunk_cards.json"
STACKS = ("e4b", "phi4", "g31b")


def datasets():
    paths = {
        "maintenance_remaining": str(
            ROOT / "OMIn_dataset/data/FAA_data/sampled_for_kg/Maintenance_remaining_for_questions.csv"
        ),
        "aircraft_annotation": str(
            ROOT / "OMIn_dataset/data/MaintNet_data/Aircraft_Annotation_DataFile.csv"
        ),
    }
    analyzer = AviationDataAnalyzer(paths)
    analyzer.load_datasets()
    return analyzer.datasets


def main() -> None:
    qpath = RUNS / "haiku_e4b_keo/questions.json"
    qids = {row["id"] for row in json.loads(qpath.read_text())}
    generator = SensemakingAnswerGenerator(
        "EMPTY",
        model="unused",
        provider="local",
        embedding_backend="local",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        use_completion_cache=False,
    )
    corpus = datasets()
    report = {"matched_published_length": 0, "checked": 0, "stacks": {}}
    for stack in STACKS:
        rows = json.loads((RUNS / "anchored_rejudge" / stack / "answers.json").read_text())
        cards = []
        matched = 0
        for row in rows:
            if row.get("question_id") not in qids:
                continue
            stored = row["chunk_tok_answer"]
            budget = int(stored["context_budget"])
            top_k = int(stored["chunks_retrieved"])
            context = generator._retrieve_basic_context(
                row["question"], corpus, budget, top_k=top_k
            )
            same = len(context) == int(stored["context_used"])
            matched += int(same)
            cards.append(
                {
                    "question_id": row["question_id"],
                    "context_budget": budget,
                    "chunks_retrieved": top_k,
                    "published_chars": int(stored["context_used"]),
                    "recovered_chars": len(context),
                    "length_matches_published": same,
                    "context": context,
                }
            )
        report["stacks"][stack] = {
            "n": len(cards),
            "length_matches": matched,
            "cards": cards,
        }
        report["checked"] += len(cards)
        report["matched_published_length"] += matched
        print(f"{stack}: {matched}/{len(cards)} recovered lengths match the published count")
    OUT.write_text(json.dumps(report))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
