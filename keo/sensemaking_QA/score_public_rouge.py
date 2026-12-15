#!/usr/bin/env python3
"""Paired intervals for the public ROUGE-L runs.

Each question is one pair. The interval is a bootstrap on the mean difference.
Holm is applied inside one model, across the arms other than the reference.
A gap whose Holm p is at least 0.05 is not detected. These scores are not
judge scores and are not pooled with the aviation matrices.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from external_bench import rouge_l
from paired_stats import compact_vs_reference, compare_all, paired_compare

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "revision_runs"
OUT = RUNS / "public_rouge_paired.json"

# Reference arm is the text (or specific-chunk) condition.
STACKS = (
    {
        "name": "graphrag_bench_280",
        "reference": "text",
        "models": {
            "gpt-5.6-luna": "graphrag_bench/protocol_edges",
            "phi4": "graphrag_bench/protocol_edges_phi4",
            "gemma4_31b": "graphrag_bench/protocol_edges_g31b",
        },
        "arms": ("text", "graph", "graph_shuffled"),
    },
    {
        "name": "lightrag_style",
        "reference": "low",
        "models": {
            "gpt-5.6-luna": "graphrag_bench/lightrag",
            "phi4": "graphrag_bench/lightrag_phi4",
            "gemma4_31b": "graphrag_bench/lightrag_g31b",
        },
        "arms": ("low", "high", "hybrid", "hybrid_shuffled"),
    },
    {
        "name": "grbench_healthcare",
        "reference": "text",
        "models": {
            "gpt-5.6-luna": "grbench/healthcare",
            "phi4": "grbench/healthcare_phi4",
            "gemma4_31b": "grbench/healthcare_g31b",
        },
        "arms": ("text", "graph", "graph_shuffled"),
    },
)


def scores_by_id(path: Path) -> dict:
    rows = json.loads(path.read_text())
    found = {}
    for row in rows:
        if row.get("error"):
            continue
        qid = str(row.get("id") or "")
        if not qid:
            continue
        found[qid] = rouge_l(str(row.get("generated_answer") or ""), str(row.get("gold_answer") or ""))
    return found


def load_model(folder: str, arms: tuple) -> dict:
    loaded = {}
    for arm in arms:
        loaded[arm] = scores_by_id(RUNS / folder / f"{arm}.json")
    return loaded


def rewire_contrast(graph: dict, shuffled: dict) -> dict:
    """Shuffled minus the real graph. One test, so there is no Holm family."""
    shared = sorted(set(graph) & set(shuffled))
    result = paired_compare(
        np.array([graph[qid] for qid in shared], dtype=float),
        np.array([shuffled[qid] for qid in shared], dtype=float),
        n_boot=10_000,
        n_perm=10_000,
        seed=1234,
    )
    return {
        "contrast": "graph_shuffled_minus_graph",
        "n": result["n_pairs"],
        "delta": round(result["mean_diff"], 3),
        "ci95": [round(result["ci95"][0], 3), round(result["ci95"][1], 3)],
        "p": round(result["p_value"], 4),
        "detected": (not result.get("degenerate")) and result["p_value"] < 0.05,
    }


def score_stacks() -> dict:
    report = {
        "method": (
            "paired percentile bootstrap 95% CI; two-sided sign-flip permutation; "
            "Holm across the non-reference arms of that model"
        ),
        "seed": 1234,
        "stacks": {},
    }
    for spec in STACKS:
        models = {}
        for model, folder in spec["models"].items():
            raw = load_model(folder, spec["arms"])
            wrapped = {
                arm: {qid: {"overall": score} for qid, score in scores.items()}
                for arm, scores in raw.items()
            }
            compared = compare_all(
                wrapped,
                reference=spec["reference"],
                metrics=("overall",),
                n_boot=10_000,
                n_perm=10_000,
                seed=1234,
            )
            summary = compact_vs_reference(compared, seed=1234)
            block = {"paired_vs_reference": summary}
            if "graph" in raw and "graph_shuffled" in raw:
                block["rewire"] = rewire_contrast(raw["graph"], raw["graph_shuffled"])
            models[model] = block
            print(spec["name"], model, "n", summary["n"], flush=True)
            for arm, row in summary["arms"].items():
                print(
                    f"  {arm} minus {spec['reference']}: {row['delta']:+.3f} "
                    f"[{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}] "
                    f"holm={row['p_holm']:.4f} detected={row['detected']}",
                    flush=True,
                )
            if "rewire" in block:
                row = block["rewire"]
                print(
                    f"  rewire: {row['delta']:+.3f} [{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}] "
                    f"p={row['p']:.4f} detected={row['detected']}",
                    flush=True,
                )
        report["stacks"][spec["name"]] = {"reference": spec["reference"], "models": models}
    return report


def main() -> None:
    report = score_stacks()
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
