#!/usr/bin/env python3
"""Answer a GRBench healthcare sample from node names, real edges, or rewired edges.

Embeddings stay on CPU. Answers use the same gpt-5.6-luna call as the
GraphRAG-Bench medical run, so the three comparisons share an answer model
and a character budget. Scores are ROUGE-L against the benchmark gold answers.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
from openai import OpenAI

from external_bench import rouge_l
from grbench_protocol import build_context, flatten_graph, load_graph


def _load_openai_key() -> None:
    if os.getenv("OPENAI_API_KEY"):
        return
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    if not os.path.exists(env_path):
        return
    for line in open(env_path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "OPENAI_API_KEY":
            os.environ["OPENAI_API_KEY"] = value.strip().strip('"').strip("'")
            return


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _sample(rows: List[dict], per_level: int, seed: int) -> List[dict]:
    import random

    rng = random.Random(seed)
    by_level = {}
    for row in rows:
        by_level.setdefault(str(row.get("level") or "unknown"), []).append(row)
    picked = []
    for name in sorted(by_level):
        group = list(by_level[name])
        rng.shuffle(group)
        picked.extend(group[:per_level])
    return picked


def _embed(texts: List[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    return np.asarray(
        model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )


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
    parser = argparse.ArgumentParser(description="GRBench healthcare text vs graph vs rewired graph.")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--per-level", type=int, default=30)
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--base-url", default=None, help="Local OpenAI-compatible server. Skips the API key.")
    parser.add_argument("--ids-from", default=None, help="Reuse these saved answer ids, in order.")
    args = parser.parse_args()

    questions = _read_jsonl(args.questions)
    for row in questions:
        row["id"] = f"healthcare-{row.get('qid')}"
    if args.ids_from:
        wanted = [row["id"] for row in json.load(open(args.ids_from))]
        by_id = {row["id"]: row for row in questions}
        sample = [by_id[qid] for qid in wanted]
    else:
        sample = _sample(questions, args.per_level, args.seed)
    print(f"loading graph questions={len(sample)}", flush=True)
    texts, neighbors, missing = flatten_graph(load_graph(args.graph))
    print(f"nodes={len(texts)} dangling_edges={missing}", flush=True)
    node_emb = _embed(texts)
    q_emb = _embed([row["question"] for row in sample])
    norms = np.linalg.norm(node_emb, axis=1)
    q_norms = np.linalg.norm(q_emb, axis=1)

    from run_graphrag_bench_protocol import _load_resume, _make_client

    client, local = _make_client(args)
    os.makedirs(args.out_dir, exist_ok=True)
    arm_names = ("text", "graph", "graph_shuffled")
    kept, arms = _load_resume(args.out_dir, arm_names, sample)
    if kept:
        print(f"resuming at {kept}/{len(sample)}", flush=True)
    for i, row in enumerate(sample):
        if i < kept:
            continue
        sims = (node_emb @ q_emb[i]) / np.maximum(norms * q_norms[i], 1e-8)
        for name in arms:
            context = build_context(
                texts, neighbors, sims.tolist(), name, args.budget, seed=args.seed + i,
            )
            answer = _answer(client, args.model, row["question"], context, local)
            arms[name].append({
                "id": row["id"],
                "level": row.get("level"),
                "question": row["question"],
                "generated_answer": answer,
                "gold_answer": row["answer"],
                "context_chars": len(context),
            })
        if (i + 1) % 5 == 0:
            print(f"answered {i + 1}/{len(sample)}", flush=True)
            for name, rows in arms.items():
                json.dump(rows, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=2)

    gold = {row["id"]: row["answer"] for row in sample}
    summary = {
        "benchmark": "GRBench",
        "domain": "healthcare",
        "n_nodes": len(texts),
        "dangling_edges": missing,
        "n_questions": len(sample),
        "per_level": args.per_level,
        "budget_chars": args.budget,
        "answer_model": args.model,
        "note": (
            "Node names versus the real healthcare edges versus those edges rewired. "
            "Not the Graph-CoT agent. The other GRBench graphs were not downloaded."
        ),
        "rouge_l": {
            name: {
                "n": float(len(rows)),
                "rouge_l": (
                    sum(rouge_l(row["generated_answer"], gold[row["id"]]) for row in rows) / len(rows)
                    if rows else 0.0
                ),
            }
            for name, rows in arms.items()
        },
    }
    for name, rows in arms.items():
        json.dump(rows, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=2)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary["rouge_l"], indent=2))


if __name__ == "__main__":
    main()
