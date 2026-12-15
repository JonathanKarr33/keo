#!/usr/bin/env python3
"""Re-check Haiku's extracted claims against the full graph prompt.

The source card for the graph arm held only the retained triples. The prompt
also held component summaries and retrieved records (full_graph_cards.py).
This does not call a judge. It reuses the claims Haiku already extracted and
asks a word-overlap question: what share of a claim's content words occur in
a given context.

The overlap threshold is fit on the length-matched chunk arm, where Haiku saw
the whole card. It is the threshold whose supported / not-in-source split
agrees best with Haiku there. Then the same threshold is applied to graph
claims against the triples alone and against the full prompt. Recommendations
are excluded, as in the judge.

This is a lexical proxy. It shows how much of the graph gap the missing card
parts could explain. It does not replace a judge reading the full card.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Sequence, Set

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
JUDGE = RUNS / "grounded_sourcecard" / "claude-haiku-4-5-20251001"
OUT = RUNS / "claim_support_rebuild.json"

STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
    "has", "had", "into", "such", "than", "then", "they", "them", "their", "there",
    "these", "those", "which", "while", "when", "where", "what", "will", "would",
    "should", "could", "can", "may", "might", "must", "also", "more", "most", "other",
    "some", "any", "all", "each", "both", "over", "under", "about", "after", "before",
    "between", "through", "during", "including", "include", "includes", "often",
    "common", "commonly", "frequent", "frequently", "issue", "issues", "related",
    "relates", "connected", "lead", "leads", "leading", "cause", "causes", "caused",
    "result", "results", "resulting", "due", "being", "been", "its", "not", "but",
    "via", "per", "within", "across", "maintenance", "aircraft", "aviation",
}


def words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 4 and w not in STOP]


def stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ers", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def vocab(text: str) -> Set[str]:
    return {stem(w) for w in words(text)}


def overlap(claim: str, context_vocab: Set[str]) -> float | None:
    content = {stem(w) for w in words(claim)}
    if not content:
        return None
    return len(content & context_vocab) / len(content)


def factual_claims(item: Dict) -> List[Dict]:
    return [c for c in item.get("claims") or [] if c.get("label") in ("supported", "contradicted", "not_in_source")]


def fit_threshold(pairs: Sequence[tuple]) -> Dict[str, float]:
    best = {"threshold": 0.5, "agreement": -1.0}
    for step in range(5, 100, 5):
        t = step / 100
        agree = mean(int((score >= t) == supported) for score, supported in pairs)
        if agree > best["agreement"]:
            best = {"threshold": t, "agreement": round(agree, 3)}
    base = mean(int(not supported) for _, supported in pairs)
    best["majority_baseline"] = round(base, 3)
    return best


def bootstrap_diff(per_q_a: Dict[str, List[int]], per_q_b: Dict[str, List[int]], reps: int = 4000, seed: int = 13):
    """Paired over questions: pooled rate of b minus pooled rate of a."""
    ids = sorted(set(per_q_a) & set(per_q_b))
    rng = random.Random(seed)

    def pooled(sample, table):
        hits = sum(sum(table[q]) for q in sample)
        n = sum(len(table[q]) for q in sample)
        return hits / n if n else 0.0

    point = pooled(ids, per_q_b) - pooled(ids, per_q_a)
    draws = []
    for _ in range(reps):
        sample = [rng.choice(ids) for _ in ids]
        draws.append(pooled(sample, per_q_b) - pooled(sample, per_q_a))
    draws.sort()
    return {
        "diff": round(point, 3),
        "ci95": [round(draws[int(0.025 * reps)], 3), round(draws[int(0.975 * reps) - 1], 3)],
        "n_questions": len(ids),
    }


def main() -> None:
    full = json.loads((RUNS / "full_graph_cards.json").read_text())["stacks"]["e4b"]["cards"]
    full_by_id = {c["question_id"]: c for c in full}
    chunk_cards = {c["question_id"]: c["context"] for c in json.loads((RUNS / "chunk_cards.json").read_text())["stacks"]["e4b"]["cards"]}

    chunk_items = json.loads((JUDGE / "e4b" / "chunk_tok_answer.json").read_text())["items"]
    pairs = []
    for item in chunk_items:
        context = vocab(chunk_cards.get(item["question_id"], ""))
        for claim in factual_claims(item):
            score = overlap(claim["text"], context)
            if score is not None:
                pairs.append((score, claim["label"] == "supported"))
    fit = fit_threshold(pairs)
    t = fit["threshold"]

    def per_question(items, context_for) -> Dict[str, List[int]]:
        table: Dict[str, List[int]] = {}
        for item in items:
            qid = item["question_id"]
            context = vocab(context_for(qid))
            bits = []
            for claim in factual_claims(item):
                score = overlap(claim["text"], context)
                if score is not None:
                    bits.append(int(score >= t))
            if bits:
                table[qid] = bits
        return table

    def rate(table):
        n = sum(len(v) for v in table.values())
        return round(sum(sum(v) for v in table.values()) / n, 3) if n else None

    graph_items = json.loads((JUDGE / "e4b" / "keo_answer.json").read_text())["items"]
    chunk_lex = per_question(chunk_items, lambda q: chunk_cards.get(q, ""))
    graph_triples = per_question(graph_items, lambda q: full_by_id[q]["path"])
    graph_full = per_question(
        graph_items,
        lambda q: "\n".join((full_by_id[q]["path"], full_by_id[q]["community"], full_by_id[q]["records"])),
    )
    graph_records = per_question(graph_items, lambda q: full_by_id[q]["records"])

    result = {
        "stack": "e4b",
        "judge_claims_from": "claude-haiku-4-5-20251001",
        "threshold_fit_on_chunk_arm": fit,
        "n_chunk_claims_for_fit": len(pairs),
        "lexical_support_rate": {
            "chunk_card": rate(chunk_lex),
            "graph_triples_only": rate(graph_triples),
            "graph_records_only": rate(graph_records),
            "graph_full_prompt": rate(graph_full),
        },
        "paired_bootstrap": {
            "full_prompt_minus_triples": bootstrap_diff(graph_triples, graph_full),
            "chunk_minus_graph_full_prompt": bootstrap_diff(graph_full, chunk_lex),
            "chunk_minus_graph_triples": bootstrap_diff(graph_triples, chunk_lex),
        },
        "note": "Word-overlap proxy on Haiku's extracted claims. Not a judge score.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
