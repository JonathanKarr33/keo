#!/usr/bin/env python3
"""Answer a GraphRAG-Bench sample with text, graph, and rewired-graph context.

Uses the local MiniLM embedder already used by KEO, then gpt-5.6-luna for the
answers so the Phi-4 server can keep generating. Writes one JSON list per arm
and a ROUGE-L summary against the benchmark gold answers.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
from openai import OpenAI

from graphrag_bench_protocol import (
    chunk_corpus,
    corpus_fingerprint,
    dual_level_orders,
    fill_budget,
    knn_neighbors,
    retrieval_orders,
    rewired_neighbors,
    score_arm,
    shuffled_themes,
    stratified_sample,
    theme_members,
)
def _embed(texts: List[str]) -> np.ndarray:
    """CPU MiniLM. The answer server already owns the GPU."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return np.asarray(
        model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )


def _load_env_key(name: str) -> None:
    if os.getenv(name):
        return
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    if not os.path.exists(env_path):
        return
    prefix = name + "="
    for line in open(env_path):
        line = line.strip()
        if line.startswith(prefix):
            os.environ[name] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return


def _make_client(args):
    """Local Phi-4, OpenRouter, or the OpenAI default. OpenRouter uses chat tokens."""
    base = args.base_url or ""
    if "openrouter.ai" in base:
        _load_env_key("OPENROUTER_API_KEY")
        from openrouter_client import make_openrouter_client, openrouter_model

        if args.model == "gpt-5.6-luna":
            args.model = openrouter_model()
        return make_openrouter_client(base_url=base), True
    if base:
        return OpenAI(base_url=base, api_key="local"), True
    _load_env_key("OPENAI_API_KEY")
    return OpenAI(), False


def resume_prefix(saved_rows, expected_ids):
    """How many saved answers can be kept, from the start, for this question list.

    A killed run writes one row per finished question, in order. A later run keeps
    that prefix only when the ids still match. A different sample starts over.
    """
    kept = 0
    for row, expected in zip(saved_rows, expected_ids):
        if not isinstance(row, dict) or row.get("id") != expected:
            break
        if not str(row.get("generated_answer") or "").strip():
            break
        kept += 1
    return kept


def _load_resume(out_dir, arm_names, sample):
    expected = [row["id"] for row in sample]
    saved = {}
    counts = []
    for name in arm_names:
        path = os.path.join(out_dir, f"{name}.json")
        if not os.path.exists(path):
            return 0, {name: [] for name in arm_names}
        saved[name] = json.load(open(path))
        counts.append(resume_prefix(saved[name], expected))
    kept = min(counts) if counts else 0
    return kept, {name: rows[:kept] for name, rows in saved.items()}


def _answer(client: OpenAI, model: str, question: str, context: str, local: bool) -> str:
    kwargs = {"max_tokens": 300, "temperature": 0} if local else {"max_completion_tokens": 300}
    response = client.chat.completions.create(
        model=model,
        **kwargs,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer from the context only. If the context does not "
                    "contain the answer, say so in one sentence."
                ),
            },
            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG-Bench text vs graph vs rewired graph.")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--per-type", type=int, default=15)
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--chunk-size", type=int, default=280)
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=40,
        help="Default size leaves room for neighbors inside the character budget. "
        "A 900-character chunk fills 1,800 characters before any edge is added.",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--base-url", default=None, help="Local OpenAI-compatible server. Skips the API key.")
    parser.add_argument("--style", choices=("graph", "lightrag"), default="graph")
    parser.add_argument("--ids-from", default=None, help="Reuse these saved answer ids, in order.")
    args = parser.parse_args()

    questions = json.load(open(args.questions))
    corpus = json.load(open(args.corpus))
    text = corpus[0]["context"] if isinstance(corpus, list) else corpus["context"]
    if args.ids_from:
        wanted = [row["id"] for row in json.load(open(args.ids_from))]
        by_id = {row["id"]: row for row in questions}
        sample = [by_id[qid] for qid in wanted]
    else:
        sample = stratified_sample(questions, args.per_type, args.seed)
    chunks = chunk_corpus(text, size=args.chunk_size, overlap=args.chunk_overlap)
    print(
        f"chunks={len(chunks)} questions={len(sample)} fingerprint={corpus_fingerprint(text)}",
        flush=True,
    )

    chunk_emb = _embed(chunks)
    if args.style == "lightrag":
        themes = theme_members(chunk_emb, n_themes=40, seed=args.seed)
        shuffled_groups = shuffled_themes(themes, seed=args.seed)
        neighbors = shuffled = None
    else:
        neighbors = knn_neighbors(chunk_emb, k=4)
        shuffled = rewired_neighbors(len(chunks), k=4, seed=args.seed)
        themes = shuffled_groups = None
    q_emb = _embed([row["question"] for row in sample])
    norms = np.linalg.norm(chunk_emb, axis=1)
    q_norms = np.linalg.norm(q_emb, axis=1)

    os.makedirs(args.out_dir, exist_ok=True)
    client, local = _make_client(args)
    arm_names = (
        ("low", "high", "hybrid", "hybrid_shuffled")
        if args.style == "lightrag"
        else ("text", "graph", "graph_shuffled")
    )
    kept, arms = _load_resume(args.out_dir, arm_names, sample)
    if kept:
        print(f"resuming at {kept}/{len(sample)}", flush=True)
    differ = 0
    for i in range(len(sample)):
        sims = (chunk_emb @ q_emb[i]) / np.maximum(norms * q_norms[i], 1e-8)
        orders = (
            dual_level_orders(sims.tolist(), themes, shuffled_groups)
            if args.style == "lightrag"
            else retrieval_orders(sims.tolist(), neighbors, shuffled)
        )
        filled = {name: fill_budget(chunks, order, args.budget) for name, order in orders.items()}
        if args.style == "lightrag":
            if filled["hybrid"] != filled["hybrid_shuffled"] or filled["low"] != filled["high"]:
                differ += 1
        elif filled["text"] != filled["graph"] or filled["graph"] != filled["graph_shuffled"]:
            differ += 1
    print(f"questions whose arms differ inside the budget: {differ}/{len(sample)}", flush=True)
    if differ == 0:
        raise SystemExit("No arm changes the context. The budget is being spent before the graph is added.")
    for i, row in enumerate(sample):
        if i < kept:
            continue
        sims = (chunk_emb @ q_emb[i]) / np.maximum(norms * q_norms[i], 1e-8)
        if args.style == "lightrag":
            orders = dual_level_orders(sims.tolist(), themes, shuffled_groups)
        else:
            orders = retrieval_orders(sims.tolist(), neighbors, shuffled)
        for name, order in orders.items():
            context = fill_budget(chunks, order, args.budget)
            answer = _answer(client, args.model, row["question"], context, local)
            arms[name].append({
                "id": row["id"],
                "question": row["question"],
                "question_type": row["question_type"],
                "generated_answer": answer,
                "gold_answer": row["answer"],
                "context_chars": len(context),
            })
        if (i + 1) % 5 == 0:
            print(f"answered {i + 1}/{len(sample)}")
            for name, rows in arms.items():
                json.dump(rows, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=2)

    gold = {row["id"]: row["answer"] for row in sample}
    summary = {
        "benchmark": "GraphRAG-Bench",
        "corpus": "medical",
        "n_chunks": len(chunks),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "n_questions": len(sample),
        "budget_chars": args.budget,
        "answer_model": args.model,
        "style": args.style,
        "note": (
            "Specific chunks, the nearest theme, and both together, with the theme reassigned. "
            "Not the LightRAG codebase."
            if args.style == "lightrag"
            else "Text chunks versus a kNN chunk graph versus that graph rewired. "
            "Not the GraphRAG or LightRAG codebases."
        ),
        "rouge_l": {name: score_arm(rows, gold) for name, rows in arms.items()},
    }
    for name, rows in arms.items():
        json.dump(rows, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary["rouge_l"], indent=2))


if __name__ == "__main__":
    main()
