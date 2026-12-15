#!/usr/bin/env python3
"""Source check on E4B by a judge outside the Claude, GPT, and Gemma families.

Same rubric, same prompt, same cards as the Haiku run (run_grounded_cards.py
inputs). The judge extracts its own claims, so agreement with Haiku is compared
on support rates per question, not claim by claim.

    python run_xfamily_source_check.py
"""

from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Dict, List

from openai import OpenAI

from grounded_judge import judge_file

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
MODEL = os.getenv("XFAMILY_MODEL", "qwen/qwen4-max")
INPUTS = RUNS / "grounded_sourcecard" / "inputs" / "e4b.json"
OUT = RUNS / "grounded_sourcecard" / MODEL.replace("/", "_") / "e4b"
HAIKU = RUNS / "grounded_sourcecard" / "claude-haiku-4-5-20251001" / "e4b"
FIELDS = ("keo_answer", "chunk_tok_answer", "keo_full_answer")
FACTUAL = ("supported", "contradicted", "not_in_source")


class OpenRouterJudge:
    provider = "openrouter"

    def __init__(self, model: str, workers: int = 12):
        self.model = model
        self.workers = workers
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

    def _create_chat_completion(self, messages, max_tokens=1600, temperature=0.0) -> str:
        for attempt in range(4):
            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=max(max_tokens, 4000), temperature=temperature,
                )
                return (response.choices[0].message.content or "").strip()
            except Exception:
                if attempt == 3:
                    raise
        return ""

    def _map_judge_calls(self, jobs, fn, label=""):
        with ThreadPoolExecutor(self.workers) as pool:
            done = 0
            for _ in pool.map(fn, jobs):
                done += 1
                if done % 20 == 0:
                    print(f"{label}: {done}/{len(jobs)}", flush=True)


def per_question(path: Path) -> Dict[str, List[int]]:
    if not path.exists():
        return {}
    out = {}
    for item in json.loads(path.read_text())["items"]:
        claims = [c for c in item.get("claims") or [] if c.get("label") in FACTUAL]
        if claims:
            out[item["question_id"]] = [int(c["label"] == "supported") for c in claims]
    return out


def pooled(table, ids):
    n = sum(len(table[q]) for q in ids)
    return sum(sum(table[q]) for q in ids) / n if n else 0.0


def diff(a: Dict, b: Dict, reps: int = 4000, seed: int = 13) -> Dict:
    ids = sorted(set(a) & set(b))
    if not ids:
        return {}
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        s = [rng.choice(ids) for _ in ids]
        draws.append(pooled(b, s) - pooled(a, s))
    draws.sort()
    return {
        "diff": round(pooled(b, ids) - pooled(a, ids), 3),
        "ci95": [round(draws[int(0.025 * reps)], 3), round(draws[int(0.975 * reps) - 1], 3)],
        "n_questions": len(ids),
    }


def summarize() -> Dict:
    result = {"judge": MODEL, "arms": {}, "contrasts": {}, "per_question_rate_correlation_with_haiku": {}}
    tables = {f: per_question(OUT / f"{f}.json") for f in FIELDS}
    for field, table in tables.items():
        ids = sorted(table)
        result["arms"][field] = {
            "n_questions": len(ids),
            "factual": sum(len(table[q]) for q in ids),
            "support_rate": round(pooled(table, ids), 3) if ids else None,
        }
        haiku = per_question(HAIKU / f"{field}.json")
        common = sorted(set(haiku) & set(table))
        if len(common) > 5:
            xs = [mean(table[q]) for q in common]
            ys = [mean(haiku[q]) for q in common]
            mx, my = mean(xs), mean(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
            result["per_question_rate_correlation_with_haiku"][field] = {
                "n": len(common), "pearson": round(num / den, 3) if den else None,
            }
    result["contrasts"]["chunks_minus_graph_path"] = diff(tables["keo_answer"], tables["chunk_tok_answer"])
    result["contrasts"]["chunks_minus_graph_full"] = diff(tables["keo_full_answer"], tables["chunk_tok_answer"])
    result["contrasts"]["graph_full_minus_path"] = diff(tables["keo_answer"], tables["keo_full_answer"])
    return result


MEDICAL_ARMS = ("text_answer", "graph_answer", "graph_shuffled_answer")
JOBS = (
    [("aviation", "e4b", f) for f in FIELDS]
    + [("aviation", s, f) for s in ("phi4", "g31b") for f in ("keo_full_answer", "chunk_tok_answer")]
    + [("medical", s, a) for s in ("luna", "phi4", "g31b") for a in MEDICAL_ARMS]
)


def summarize_stack(name: str, graph_field: str, text_field: str, extra: Dict[str, str]) -> Dict:
    root = OUT.parent / name
    tables = {f: per_question(root / f"{f}.json") for f in (graph_field, text_field, *extra.values())}
    out = {"arms": {}, "contrasts": {}}
    for field, table in tables.items():
        ids = sorted(table)
        out["arms"][field] = {
            "n_questions": len(ids),
            "factual": sum(len(table[q]) for q in ids),
            "supported": sum(sum(table[q]) for q in ids),
            "support_rate": round(pooled(table, ids), 3) if ids else None,
        }
    out["contrasts"][f"{text_field}_minus_{graph_field}"] = diff(tables[graph_field], tables[text_field])
    for label, field in extra.items():
        out["contrasts"][label] = diff(tables[graph_field], tables[field])
    return out


def main() -> None:
    judge = OpenRouterJudge(MODEL)
    for domain, stack, field in JOBS:
        name = stack if domain == "aviation" else f"medical_{stack}"
        out_dir = OUT.parent / name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== {name} {field} ===", flush=True)
        doc = judge_file(
            str(INPUTS.parent / f"{name}.json"), str(out_dir / f"{field}.json"), judge,
            field=field, sensemaking_only=(domain == "aviation"), domain=domain,
        )
        print(f"{name} {field} scored={doc['n_scored']} parse_errors={doc.get('n_parse_error')}", flush=True)
    summary = {"judge": MODEL, "e4b": summarize()}
    for stack in ("phi4", "g31b"):
        summary[stack] = summarize_stack(stack, "keo_full_answer", "chunk_tok_answer", {})
    for stack in ("luna", "phi4", "g31b"):
        summary[f"medical_{stack}"] = summarize_stack(
            f"medical_{stack}", "graph_answer", "text_answer", {"rewired_minus_graph": "graph_shuffled_answer"}
        )
    (OUT.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
