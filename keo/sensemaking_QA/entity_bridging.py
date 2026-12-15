#!/usr/bin/env python3
"""Do unsupported graph claims build on the graph's entity names?

For each question, the entity list is every head and tail in the retained graph
path. For each factual claim, count how many of those names it mentions (whole
phrase, case-insensitive). Compare unsupported claims in the graph answer with
unsupported claims in the chunk answer for the same question, against the same
entity list. A claim naming two or more path entities is a "bridge": it states
a link between graph nodes.

    python entity_bridging.py [stack] [judge_dir_name]
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs" / "grounded_sourcecard"
UNSUPPORTED = ("not_in_source", "contradicted")


def names_for(row: Dict) -> List[str]:
    triples = ((row.get("keo_answer") or {}).get("evidence") or {}).get("triples") or []
    names = {str(t.get(k) or "").strip().lower() for t in triples for k in ("head", "tail")}
    return sorted(n for n in names if len(n) >= 4)


def mentions(text: str, names: List[str]) -> int:
    low = text.lower()
    return sum(1 for n in names if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low))


def claims(path: Path, labels) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for item in json.loads(path.read_text())["items"]:
        for c in item.get("claims") or []:
            if c.get("label") in labels:
                out.setdefault(item["question_id"], []).append(c["text"])
    return out


def main() -> None:
    stack = sys.argv[1] if len(sys.argv) > 1 else "e4b"
    judge = sys.argv[2] if len(sys.argv) > 2 else "qwen_qwen4-max"
    rows = {r["question_id"]: r for r in json.loads((RUNS / "inputs" / f"{stack}.json").read_text())}
    root = RUNS / judge / stack
    sets = {
        "graph_unsupported": claims(root / "keo_full_answer.json", UNSUPPORTED),
        "graph_supported": claims(root / "keo_full_answer.json", ("supported",)),
        "chunk_unsupported": claims(root / "chunk_tok_answer.json", UNSUPPORTED),
        "chunk_supported": claims(root / "chunk_tok_answer.json", ("supported",)),
    }
    tables: Dict[str, Dict[str, List[int]]] = {}
    result = {"stack": stack, "judge": judge, "sets": {}}
    for label, by_q in sets.items():
        table = {}
        for q, texts in by_q.items():
            names = names_for(rows.get(q, {}))
            if names:
                table[q] = [mentions(t, names) for t in texts]
        tables[label] = table
        flat = [m for v in table.values() for m in v]
        result["sets"][label] = {
            "n_claims": len(flat),
            "share_naming_any_path_entity": round(sum(m >= 1 for m in flat) / len(flat), 3) if flat else None,
            "share_bridging_two_or_more": round(sum(m >= 2 for m in flat) / len(flat), 3) if flat else None,
        }

    def boot(a, b, k, reps=4000, seed=13):
        ids = sorted(set(a) & set(b))
        rng = random.Random(seed)

        def share(t, qs):
            flat = [m for q in qs for m in t[q]]
            return sum(m >= k for m in flat) / len(flat) if flat else 0.0

        point = share(a, ids) - share(b, ids)
        draws = sorted(share(a, s) - share(b, s) for s in ([rng.choice(ids) for _ in ids] for _ in range(reps)))
        return {"diff": round(point, 3), "ci95": [round(draws[100], 3), round(draws[3899], 3)], "n_questions": len(ids)}

    result["graph_minus_chunk_unsupported_naming_entity"] = boot(tables["graph_unsupported"], tables["chunk_unsupported"], 1)
    result["graph_minus_chunk_unsupported_bridging"] = boot(tables["graph_unsupported"], tables["chunk_unsupported"], 2)
    out = HERE / "revision_runs" / f"entity_bridging_{stack}_{judge}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
