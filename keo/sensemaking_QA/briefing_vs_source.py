#!/usr/bin/env python3
"""Per-question briefing score against source check, E4B, plus claim counts.

Briefing: anchored Haiku and Sonnet means over the five holistic criteria, the
judges that never see the retrieved text. Source check: support rate against
the full text the answerer saw. Haiku's full-prompt labels are used once that
rescore has all 83 items; until then Qwen4-Max's full-prompt labels, and
failing that the local entailment model at 0.9. The output says which.

Counts are per answer: factual claims, supported claims, unsupported claims.
A rate alone hides that a longer answer can have more of both.
"""

from __future__ import annotations

import glob
import json
import random
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
JUDGE = RUNS / "grounded_sourcecard" / "claude-haiku-4-5-20251001" / "e4b"
FIG = HERE.parent.parent / "papers" / "latex" / "figures" / "briefing_vs_source.pdf"
OUT = RUNS / "briefing_vs_source.json"
NLI_CUT = 0.9
FACTUAL = ("supported", "contradicted", "not_in_source")


def briefing(judge: str) -> Dict[str, Dict[str, float]]:
    path = sorted(glob.glob(str(RUNS / "anchored_rejudge" / "e4b" / judge / "global_sensemaking_evaluation_2*[0-9].json")))[-1]
    doc = json.loads(Path(path).read_text())
    out: Dict[str, Dict[str, float]] = {}
    for arm, key in (("graph", "keo_global"), ("chunks", "chunk_tok_global")):
        for row in doc[key]["individual_evaluations"]:
            vals = [v for v in (row.get("global_metrics") or {}).values() if isinstance(v, (int, float))]
            if vals:
                out.setdefault(row["question_id"], {})[arm] = mean(vals)
    return out


def haiku_counts(name: str, root: Path = JUDGE) -> Dict[str, Tuple[int, int]]:
    items = json.loads((root / name).read_text())["items"]
    out = {}
    for item in items:
        claims = [c for c in item.get("claims") or [] if c.get("label") in FACTUAL]
        out[item["question_id"]] = (sum(c["label"] == "supported" for c in claims), len(claims))
    return out


def nli_counts(rows: List[Dict], cut: float) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, List[int]] = {}
    for c in rows:
        out.setdefault(c["question_id"], []).append(int(c["p_entail"] >= cut))
    return {q: (sum(v), len(v)) for q, v in out.items()}


def support_source() -> Tuple[str, Dict[str, Tuple[int, int]], Dict[str, Tuple[int, int]]]:
    full = JUDGE / "keo_full_answer.json"
    if full.exists() and json.loads(full.read_text()).get("n_scored", 0) >= 83:
        return "haiku_full_prompt", haiku_counts("keo_full_answer.json"), haiku_counts("chunk_tok_answer.json")
    qwen = JUDGE.parent.parent / "qwen_qwen4-max" / "e4b"
    if (qwen / "keo_full_answer.json").exists():
        return (
            "qwen4_max_full_prompt",
            haiku_counts("keo_full_answer.json", qwen),
            haiku_counts("chunk_tok_answer.json", qwen),
        )
    nli = json.loads((RUNS / "nli_source_check_claims.json").read_text())
    return f"entailment_model_at_{NLI_CUT}", nli_counts(nli["graph_full"], NLI_CUT), nli_counts(nli["chunks"], NLI_CUT)


def paired_mean_diff(values: Dict[str, float], reps: int = 4000, seed: int = 13) -> Dict:
    ids = sorted(values)
    rng = random.Random(seed)
    draws = sorted(mean(values[rng.choice(ids)] for _ in ids) for _ in range(reps))
    return {
        "diff": round(mean(values[q] for q in ids), 3),
        "ci95": [round(draws[int(0.025 * reps)], 3), round(draws[int(0.975 * reps) - 1], 3)],
        "n_questions": len(ids),
    }


def spearman(xs: List[float], ys: List[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 3) if den else 0.0


def main() -> None:
    source, graph_sup, chunk_sup = support_source()
    path_sup = haiku_counts("keo_answer.json")
    judges = {"haiku": briefing("haiku"), "sonnet": briefing("sonnet")}

    counts = {}
    for label, g, c in (("haiku_path", path_sup, haiku_counts("chunk_tok_answer.json")), (source, graph_sup, chunk_sup)):
        ids = sorted(set(g) & set(c))
        counts[label] = {
            "graph_claims_per_answer": round(mean(g[q][1] for q in ids), 2),
            "chunk_claims_per_answer": round(mean(c[q][1] for q in ids), 2),
            "graph_supported_per_answer": round(mean(g[q][0] for q in ids), 2),
            "chunk_supported_per_answer": round(mean(c[q][0] for q in ids), 2),
            "graph_unsupported_per_answer": round(mean(g[q][1] - g[q][0] for q in ids), 2),
            "chunk_unsupported_per_answer": round(mean(c[q][1] - c[q][0] for q in ids), 2),
            "unsupported_graph_minus_chunk": paired_mean_diff({q: (g[q][1] - g[q][0]) - (c[q][1] - c[q][0]) for q in ids}),
            "supported_graph_minus_chunk": paired_mean_diff({q: g[q][0] - c[q][0] for q in ids}),
        }

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    relation = {}
    for ax, (judge, scores) in zip(axes, judges.items()):
        xs, ys = [], []
        for q, s in scores.items():
            if "graph" in s and "chunks" in s and q in graph_sup and q in chunk_sup and graph_sup[q][1] and chunk_sup[q][1]:
                xs.append(s["chunks"] - s["graph"])
                ys.append(chunk_sup[q][0] / chunk_sup[q][1] - graph_sup[q][0] / graph_sup[q][1])
        both = sum((x > 0) == (y > 0) for x, y in zip(xs, ys) if x != 0 and y != 0)
        decided = sum(1 for x, y in zip(xs, ys) if x != 0 and y != 0)
        relation[judge] = {
            "n": len(xs),
            "spearman": spearman(xs, ys),
            "same_sign_share": round(both / decided, 3) if decided else None,
            "briefing_prefers_graph": sum(x < 0 for x in xs),
            "source_prefers_graph": sum(y < 0 for y in ys),
        }
        ax.axhline(0, color="0.7", lw=0.8)
        ax.axvline(0, color="0.7", lw=0.8)
        ax.scatter(xs, ys, s=12, alpha=0.7, color="#3b6ea5")
        ax.set_title(f"{judge.capitalize()} briefing ($\\rho$={relation[judge]['spearman']:+.2f})", fontsize=9)
        ax.set_xlabel("Briefing: chunks minus graph", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Support rate: chunks minus graph", fontsize=8)
    note = {
        "haiku_full_prompt": "Haiku, full prompt",
        "qwen4_max_full_prompt": "Qwen4-Max, full prompt",
    }.get(source, f"entailment model at {NLI_CUT}, full prompt")
    fig.suptitle(f"Gemma-4 E4B, per question. Source check: {note}", fontsize=8)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    fig.savefig(FIG.with_suffix(".png"), dpi=160)

    result = {"support_source": source, "counts": counts, "briefing_vs_source": relation}
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
