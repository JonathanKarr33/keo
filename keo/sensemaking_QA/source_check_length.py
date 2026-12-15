#!/usr/bin/env python3
"""Is the source-check gap just answer length?

Graph answers on E4B are longer. A longer answer can hold more claims and a
lower support rate for that reason alone. Three checks, per judge file:

1. Claims per 100 words, supported and unsupported, for each arm.
2. The support-rate gap on the quarter of questions with the smallest
   graph-to-chunk length ratio.
3. Per question, gap = a + b * log(graph words / chunk words). The intercept a
   is the gap at equal length. When no question has near-equal lengths, a is an
   extrapolation and the output says so. Bootstrap over questions.

    python source_check_length.py [stack] [judge_dir_name]
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Dict, Tuple

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs" / "grounded_sourcecard"
FACTUAL = ("supported", "contradicted", "not_in_source")


def counts(path: Path) -> Dict[str, Tuple[int, int]]:
    out = {}
    for item in json.loads(path.read_text())["items"]:
        claims = [c for c in item.get("claims") or [] if c.get("label") in FACTUAL]
        if claims:
            out[item["question_id"]] = (sum(c["label"] == "supported" for c in claims), len(claims))
    return out


def fit(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return my - b * mx, b


def main() -> None:
    stack = sys.argv[1] if len(sys.argv) > 1 else "e4b"
    judge = sys.argv[2] if len(sys.argv) > 2 else "qwen_qwen4-max"
    graph_field = "keo_full_answer"
    rows = {r["question_id"]: r for r in json.loads((RUNS / "inputs" / f"{stack}.json").read_text())}
    graph = counts(RUNS / judge / stack / f"{graph_field}.json")
    chunk = counts(RUNS / judge / stack / "chunk_tok_answer.json")
    ids = sorted(set(graph) & set(chunk))
    words = {
        q: (len(rows[q][graph_field]["answer"].split()), len(rows[q]["chunk_tok_answer"]["answer"].split()))
        for q in ids
    }

    def per100(table, which):
        total_words = sum(words[q][which] for q in ids)
        sup = sum(table[q][0] for q in ids)
        uns = sum(table[q][1] - table[q][0] for q in ids)
        return {"supported": round(100 * sup / total_words, 2), "unsupported": round(100 * uns / total_words, 2)}

    def gap(q):
        return chunk[q][0] / chunk[q][1] - graph[q][0] / graph[q][1]

    ratio = {q: words[q][0] / max(1, words[q][1]) for q in ids}
    near = sorted(ids, key=lambda q: ratio[q])[: max(5, len(ids) // 4)]
    points = [(math.log(words[q][0] / max(1, words[q][1])), gap(q)) for q in ids]
    a, b = fit(points)
    rng = random.Random(13)
    boots = []
    for _ in range(4000):
        a_s, _ = fit([points[rng.randrange(len(points))] for _ in points])
        boots.append(a_s)
    boots.sort()

    def pooled_gap(qs):
        g = sum(graph[q][0] for q in qs) / sum(graph[q][1] for q in qs)
        c = sum(chunk[q][0] for q in qs) / sum(chunk[q][1] for q in qs)
        return round(c - g, 3)

    near_boot = []
    for _ in range(4000):
        s = [near[rng.randrange(len(near))] for _ in near]
        near_boot.append(pooled_gap(s))
    near_boot.sort()
    result = {
        "judge": judge,
        "stack": stack,
        "n_questions": len(ids),
        "median_words": {"graph": sorted(w[0] for w in words.values())[len(ids) // 2],
                         "chunks": sorted(w[1] for w in words.values())[len(ids) // 2]},
        "per_100_words": {"graph": per100(graph, 0), "chunks": per100(chunk, 1)},
        "length_ratio_quartiles": [round(sorted(ratio.values())[int(len(ids) * p)], 2) for p in (0.25, 0.5, 0.75)],
        "shortest_ratio_quarter": {
            "n_questions": len(near),
            "max_ratio": round(max(ratio[q] for q in near), 2),
            "chunk_minus_graph_rate": pooled_gap(near),
            "ci95": [near_boot[100], near_boot[3899]],
        },
        "regression_on_log_length_ratio": {
            "gap_at_equal_length": round(a, 3),
            "ci95": [round(boots[100], 3), round(boots[3899], 3)],
            "slope": round(b, 3),
            "extrapolated": min(ratio.values()) > 1.25,
        },
    }
    out = HERE / "revision_runs" / f"source_check_length_{stack}_{judge}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
