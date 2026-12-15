#!/usr/bin/env python3
"""Recover the full context the graph answerer saw.

The published graph answers stored the retained triples, but the prompt also
held the summaries of the three largest components and up to three retrieved
records. The source card used only the triples. This rebuilds the other two
parts with the same local retriever and the same graph, then compares the
total with the stored context budget, which is what the chunk arm was filled
to. No answer model or judge is called.

The path text here is the triples, one per line. The published path was the
depth-first sentence over those triples, so its length can differ slightly.
"""

from __future__ import annotations

import json
from pathlib import Path

from answer_generator import SensemakingAnswerGenerator
from save_chunk_cards import datasets

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
OUT = RUNS / "full_graph_cards.json"
STACKS = ("e4b", "phi4", "g31b")


def path_lines(triples) -> str:
    return "\n".join(
        f'{t.get("head")} — {t.get("relation") or "related_to"} — {t.get("tail")}'
        for t in triples or []
        if isinstance(t, dict)
    )


def main() -> None:
    qids = {row["id"] for row in json.loads((RUNS / "haiku_e4b_keo/questions.json").read_text())}
    corpus = datasets()
    report = {"stacks": {}}
    for stack in STACKS:
        rows = json.loads((RUNS / "anchored_rejudge" / stack / "answers.json").read_text())
        meta = json.loads((RUNS / "anchored_rejudge" / stack / "answers_meta.json").read_text())
        generator = SensemakingAnswerGenerator(
            "EMPTY",
            model="unused",
            provider="local",
            embedding_backend="local",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            use_completion_cache=False,
        )
        generator.load_knowledge_graph(str((HERE / meta["kg_path"]).resolve()))
        cards = []
        for row in rows:
            if row.get("question_id") not in qids:
                continue
            graph = row.get("keo_answer")
            chunk = row.get("chunk_tok_answer")
            if not isinstance(graph, dict) or not isinstance(chunk, dict):
                continue
            question = row["question"]
            triples = (graph.get("evidence") or {}).get("triples") or []
            path = path_lines(triples)
            community = generator._get_community_summaries(question)
            records = generator._retrieve_basic_context(question, corpus, 2000, top_k=3)
            budget = int(chunk.get("context_budget") or 0)
            cards.append({
                "question_id": row["question_id"],
                "budget": budget,
                "path_chars": len(path),
                "community_chars": len(community),
                "records_chars": len(records),
                "path": path,
                "community": community,
                "records": records,
            })
        total = [c["path_chars"] + c["community_chars"] + c["records_chars"] for c in cards]
        within = sum(
            1 for c, t in zip(cards, total)
            if c["budget"] and abs(t - c["budget"]) <= 0.15 * c["budget"]
        )
        report["stacks"][stack] = {
            "kg_path": meta["kg_path"],
            "n": len(cards),
            "total_within_15pct_of_budget": within,
            "cards": cards,
        }
        print(f"{stack}: {len(cards)} cards, rebuilt total within 15% of budget on {within}")
    OUT.write_text(json.dumps(report))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
