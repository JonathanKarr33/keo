#!/usr/bin/env python3
"""How related to the question are the records each arm hands the answerer?

Reads the contexts captured by graph_records_experiment.py and embeds every
record line with the generator's own local embedder. Per question: mean cosine
of the records to the question, for chunks and for graph-selected narratives.
Then asks whether the per-question relevance gap tracks the per-question
source-check gap (Qwen4-Max).

    python selection_relevance.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "revision_runs" / "graph_records_form"
JUDGE = OUT / "qwen_qwen4-max"


def records(context: str):
    lines = [l[2:].strip() for l in context.splitlines() if l.startswith("- ")]
    return [re.sub(r"^NARRATIVE:\s*", "", l).rstrip(".").strip() for l in lines if len(l) > 10]


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_mean(d, reps=4000, seed=13):
    rng = random.Random(seed)
    n = len(d)
    draws = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(reps))
    return [round(draws[int(0.025 * reps)], 3), round(draws[int(0.975 * reps) - 1], 3)]


def main() -> None:
    from answer_generator import SensemakingAnswerGenerator
    from graph_records_experiment import BASE_URL, MODEL
    from run_xfamily_source_check import per_question

    gen = SensemakingAnswerGenerator("EMPTY", model=MODEL, provider="local", base_url=BASE_URL,
                                     embedding_backend="local", use_completion_cache=False)
    rows = json.loads((OUT / "answers.json").read_text())
    support = {arm: per_question(JUDGE / f"{arm}.json") for arm in ("chunk_tok", "graph_records")}

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / (np.linalg.norm(v) or 1.0)

    per_q = []
    for r in rows:
        q = unit(gen._get_embedding_cached(r["question"]))
        entry = {"question_id": r["question_id"]}
        for arm in ("chunk_tok", "graph_records"):
            recs = records(r[f"{arm}_answer"]["evidence"]["chunks"][0])
            sims = [float(unit(gen._get_embedding_cached(t)) @ q) for t in recs]
            entry[arm] = {"n_records": len(recs), "mean_cos": float(np.mean(sims)) if sims else None,
                          "max_cos": float(np.max(sims)) if sims else None}
        per_q.append(entry)
    gen._save_cache()

    usable = [e for e in per_q if e["chunk_tok"]["mean_cos"] is not None and e["graph_records"]["mean_cos"] is not None]
    gap = [e["chunk_tok"]["mean_cos"] - e["graph_records"]["mean_cos"] for e in usable]
    max_gap = [e["chunk_tok"]["max_cos"] - e["graph_records"]["max_cos"] for e in usable]

    def rate(table, qid):
        v = table.get(qid) or []
        return sum(v) / len(v) if v else None

    pairs = [(g, rate(support["chunk_tok"], e["question_id"]) - rate(support["graph_records"], e["question_id"]))
             for g, e in zip(gap, usable)
             if rate(support["chunk_tok"], e["question_id"]) is not None and rate(support["graph_records"], e["question_id"]) is not None]

    summary = {
        "n_questions": len(usable),
        "mean_cos_chunks": round(float(np.mean([e["chunk_tok"]["mean_cos"] for e in usable])), 3),
        "mean_cos_graph_records": round(float(np.mean([e["graph_records"]["mean_cos"] for e in usable])), 3),
        "mean_cos_gap": round(float(np.mean(gap)), 3), "mean_cos_gap_ci95": boot_mean(gap),
        "share_questions_chunks_more_related": round(sum(1 for g in gap if g > 0) / len(gap), 3),
        "max_cos_gap": round(float(np.mean(max_gap)), 3), "max_cos_gap_ci95": boot_mean(max_gap),
        "spearman_relevance_gap_vs_support_gap": round(spearman([p[0] for p in pairs], [p[1] for p in pairs]), 3),
        "n_pairs_for_spearman": len(pairs),
    }
    (OUT / "selection_relevance.json").write_text(json.dumps({"summary": summary, "per_question": per_q}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
