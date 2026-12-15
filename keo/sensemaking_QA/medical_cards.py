#!/usr/bin/env python3
"""Rebuild the GraphRAG-Bench medical contexts for the source check.

The medical answer files store context_chars, not the context. The runner is
deterministic: 280-character chunks with 40 overlap, MiniLM embeddings, a
4-nearest-neighbor chunk graph, a seed-13 rewiring, and a 1,800-character fill.
This reruns that retrieval for the saved question ids, with no answer model.
A card counts only when its length equals the stored context_chars.

All three arms are chunk text, so each card is the whole context its
answerer saw. That is the comparison the aviation graph card could not give.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from graphrag_bench_protocol import (
    chunk_corpus,
    corpus_fingerprint,
    fill_budget,
    knn_neighbors,
    retrieval_orders,
    rewired_neighbors,
)
from run_graphrag_bench_protocol import _embed

HERE = Path(__file__).resolve().parent
BENCH = HERE / "revision_runs" / "graphrag_bench"
OUT = HERE / "revision_runs" / "medical_cards.json"
RUNS = {"luna": "protocol_edges", "phi4": "protocol_edges_phi4", "g31b": "protocol_edges_g31b"}
ARMS = ("text", "graph", "graph_shuffled")
EXPECTED_FINGERPRINT = "ef5344e3aaf9"


def main() -> None:
    corpus = json.loads((BENCH / "medical_corpus.json").read_text())
    text = corpus[0]["context"] if isinstance(corpus, list) else corpus["context"]
    fingerprint = corpus_fingerprint(text)
    chunks = chunk_corpus(text, size=280, overlap=40)
    chunk_emb = _embed(chunks)
    neighbors = knn_neighbors(chunk_emb, k=4)
    rewired = rewired_neighbors(len(chunks), k=4, seed=13)
    norms = np.linalg.norm(chunk_emb, axis=1)
    report = {
        "fingerprint": fingerprint,
        "fingerprint_matches": fingerprint == EXPECTED_FINGERPRINT,
        "n_chunks": len(chunks),
        "stacks": {},
    }
    for stack, folder in RUNS.items():
        saved = {arm: json.loads((BENCH / folder / f"{arm}.json").read_text()) for arm in ARMS}
        questions = [row["question"] for row in saved["text"]]
        q_emb = _embed(questions)
        q_norms = np.linalg.norm(q_emb, axis=1)
        items = []
        matched = 0
        for i, base in enumerate(saved["text"]):
            sims = (chunk_emb @ q_emb[i]) / np.maximum(norms * q_norms[i], 1e-8)
            orders = retrieval_orders(sims.tolist(), neighbors, rewired)
            row = {"question_id": base["id"], "question": base["question"]}
            ok = True
            for arm in ARMS:
                stored = saved[arm][i]
                assert stored["id"] == base["id"]
                context = fill_budget(chunks, orders[arm], 1800)
                same = len(context) == int(stored["context_chars"])
                ok = ok and same
                row[f"{arm}_answer"] = {
                    "answer": stored["generated_answer"],
                    "evidence": {"chunks": [context]} if same else {},
                }
            matched += int(ok)
            items.append(row)
        report["stacks"][stack] = {"n": len(items), "all_arms_length_match": matched, "rows": items}
        print(f"{stack}: {matched}/{len(items)} questions match the stored length on all three arms")
    OUT.write_text(json.dumps(report))
    print(f"fingerprint {fingerprint} matches={report['fingerprint_matches']} chunks={len(chunks)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
