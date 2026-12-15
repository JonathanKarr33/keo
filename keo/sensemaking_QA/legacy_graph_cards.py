#!/usr/bin/env python3
"""Rebuild the published graph prompt with the retriever that produced it.

The current retriever breaks spanning-tree ties toward query seeds, which the
published runs did not do. This loads the 7 Oct 2026 committed retriever
(revision_runs/legacy/legacy_answer_generator.py, from git c3398ce8) and
rebuilds the full graph prompt: path, component summaries, and records.

Published runs used 3 hops and 10 seeds (the code default), which these
rebuilds use. A card is the published prompt only when both checks pass:
  - edge match: the stored triples, read as unordered endpoint pairs, are all
    in the rebuilt edge set, and when fewer than 50 were stored (no cap) the
    two sets are equal;
  - length match: path + summaries + records differs from the stored budget
    by the same constant on every question of the stack.
No answer model or judge is called.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "revision_runs" / "legacy"))

from legacy_answer_generator import SensemakingAnswerGenerator  # noqa: E402
from save_chunk_cards import datasets  # noqa: E402

RUNS = HERE / "revision_runs"
OUT = RUNS / "legacy_graph_cards.json"
STACKS = ("e4b", "phi4", "g31b")


def pair(t):
    return tuple(sorted((str(t.get("head")), str(t.get("tail")))))


def edges_match(rebuilt, stored) -> bool:
    built = {pair(t) for t in rebuilt}
    kept = {pair(t) for t in stored}
    if not kept <= built:
        return False
    return len(stored) >= 50 or kept == built


def all_triples(generator, question):
    """Every retained edge, not the first 50 the evidence record keeps."""
    import networkx as nx

    graph = generator.knowledge_graph
    seeds = []
    query = generator.embedder.embed(question)
    for node in graph.nodes():
        if node in generator.graph_retriever.embeddings:
            seeds.append((node, generator.graph_retriever.calculate_semantic_similarity(
                query, generator.graph_retriever.embeddings[node])))
    seeds.sort(key=lambda x: x[1], reverse=True)
    nodes = {n for n, _ in seeds[:10]}
    for _ in range(3):
        nodes |= {m for n in list(nodes) if n in graph for m in graph.neighbors(n)}
    sub = graph.subgraph(nodes)
    und = sub.to_undirected() if sub.is_directed() else sub
    triples = []
    for comp in nx.connected_components(und):
        if len(comp) < 2:
            continue
        tree = generator._find_maximum_spanning_tree(und.subgraph(comp))
        for u, v in tree.edges():
            triples.append({"head": u, "tail": v})
    return triples


def main() -> None:
    qids = {row["id"] for row in json.loads((RUNS / "haiku_e4b_keo/questions.json").read_text())}
    corpus = datasets()
    report = {"retriever": "git c3398ce8 answer_generator.py", "stacks": {}}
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
            path = generator._retrieve_graph_context(question, 3, 10)
            rebuilt = all_triples(generator, question)
            community = generator._get_community_summaries(question)
            records = generator._retrieve_basic_context(question, corpus, 2000, top_k=3)
            stored = (graph.get("evidence") or {}).get("triples") or []
            budget = int(chunk.get("context_budget") or 0)
            total = len(path) + len(community) + len(records)
            cards.append({
                "question_id": row["question_id"],
                "budget": budget,
                "rebuilt_chars": total,
                "offset": budget - total,
                "n_stored": len(stored),
                "n_rebuilt": len(rebuilt),
                "edges_match": edges_match(rebuilt, stored),
                "path": path,
                "community": community,
                "records": records,
            })
        offsets = Counter(c["offset"] for c in cards)
        constant, _ = offsets.most_common(1)[0]
        for card in cards:
            card["length_match"] = card["offset"] == constant
            card["verified"] = card["edges_match"] and card["length_match"]
        report["stacks"][stack] = {
            "kg_path": meta["kg_path"],
            "n": len(cards),
            "constant_offset": constant,
            "edges_match": sum(c["edges_match"] for c in cards),
            "length_match": sum(c["length_match"] for c in cards),
            "verified": sum(c["verified"] for c in cards),
            "cards": cards,
        }
        s = report["stacks"][stack]
        print(
            f"{stack}: n={s['n']} offset={constant} edges_match={s['edges_match']} "
            f"length_match={s['length_match']} verified={s['verified']}"
        )
    OUT.write_text(json.dumps(report))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
