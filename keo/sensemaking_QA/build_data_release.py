#!/usr/bin/env python3
"""Build an anonymous data release for the KEO revision.

The release holds the questions, graphs, answers, and judge files behind the
reported numbers. It does not hold API keys, annotator passwords, or index
caches. Official GraphRAG and LightRAG stay in their own section. The
900-character GraphRAG-Bench pass is included and marked as not a graph test.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_stats import compact_vs_reference, compare_all, load_arms

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "revision_runs"
OUT = ROOT / "data_release"

CRITERIA = (
    "global_perspective",
    "theme_identification",
    "synthesis_quality",
    "strategic_value",
    "pattern_recognition",
)

# Rounded holistic means already printed in the manuscript and the letter.
ANCHORED = {
    "e4b_haiku": {
        "textchunkrag": 2.417,
        "keo": 2.222,
        "chunk_tok": 2.508,
        "chunk_sum": 2.590,
        "chunk_dedup": 2.467,
        "keo_shuf": 2.267,
        "keo_norel": 2.195,
    },
    "e4b_sonnet": {
        "textchunkrag": 1.901,
        "keo": 1.961,
        "chunk_tok": 2.007,
        "chunk_sum": 2.152,
        "chunk_dedup": 1.877,
        "keo_shuf": 1.952,
        "keo_norel": 1.952,
    },
    "e4b_gpt": {
        "textchunkrag": 2.347,
        "keo": 2.386,
        "chunk_tok": 2.439,
        "chunk_sum": 2.511,
        "chunk_dedup": 2.325,
        "keo_shuf": 2.330,
        "keo_norel": 2.352,
    },
    "phi4_haiku": {
        "textchunkrag": 2.371,
        "keo": 2.424,
        "chunk_tok": 2.366,
        "chunk_sum": 2.542,
        "chunk_dedup": 2.386,
        "keo_shuf": 2.414,
        "keo_norel": 2.506,
    },
    "phi4_sonnet": {
        "textchunkrag": 2.002,
        "keo": 2.188,
        "chunk_tok": 2.087,
        "chunk_sum": 2.272,
        "chunk_dedup": 1.986,
        "keo_shuf": 2.152,
        "keo_norel": 2.212,
    },
    "g31b_haiku": {
        "textchunkrag": 2.935,
        "keo": 3.207,
        "chunk_tok": 3.166,
        "chunk_sum": 3.202,
        "chunk_dedup": 2.925,
        "keo_shuf": 3.258,
        "keo_norel": 3.193,
    },
    "phi4_gpt": {
        "textchunkrag": 2.386,
        "keo": 2.439,
        "chunk_tok": 2.458,
        "chunk_sum": 2.571,
        "chunk_dedup": 2.359,
        "keo_shuf": 2.431,
        "keo_norel": 2.431,
    },
    "g31b_gpt": {
        "textchunkrag": 2.802,
        "keo": 2.908,
        "chunk_tok": 3.075,
        "chunk_sum": 2.973,
        "chunk_dedup": 2.802,
        "keo_shuf": 2.942,
        "keo_norel": 3.058,
    },
}

ANCHORED_FILES = {
    "e4b_haiku": "anchored_rejudge/e4b/haiku",
    "e4b_sonnet": "anchored_rejudge/e4b/sonnet",
    "e4b_gpt": "anchored_rejudge/e4b/gpt",
    "phi4_haiku": "anchored_rejudge/phi4/haiku",
    "phi4_sonnet": "anchored_rejudge/phi4/sonnet",
    "phi4_gpt": "anchored_rejudge/phi4/gpt",
    "g31b_haiku": "anchored_rejudge/g31b/haiku",
    "g31b_gpt": "anchored_rejudge/g31b/gpt",
}


def _tokens(text: str) -> list[str]:
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text or "").split() if t]


def rouge_l(prediction: str, gold: str) -> float:
    pred = _tokens(prediction)
    ref = _tokens(gold)
    if not pred or not ref:
        return 0.0
    prev = [0] * (len(ref) + 1)
    for tok in pred:
        cur = [0]
        for j, rtok in enumerate(ref, start=1):
            cur.append(prev[j - 1] + 1 if tok == rtok else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    prec = lcs / len(pred)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def holistic(metrics: dict) -> float:
    return sum(metrics[name] for name in CRITERIA) / len(CRITERIA)


def latest_complete(directory: Path) -> Path | None:
    chosen = None
    for path in sorted(directory.glob("global_sensemaking_evaluation_*.json")):
        if "judge_meta" in path.name:
            continue
        payload = read_json(path)
        if payload.get("complete") is True and not payload.get("partial"):
            chosen = path
    return chosen


def arm_means(path: Path) -> dict:
    payload = read_json(path)
    out = {}
    for name, block in payload["by_method"].items():
        metrics = block["global_metrics"]
        if block.get("incomplete") or metrics.get("total_evaluated") != 83:
            raise SystemExit(f"{path} arm {name} is not a complete 83-question score")
        if block.get("failed_question_ids"):
            raise SystemExit(f"{path} arm {name} has failed questions")
        out[name] = {
            "n": 83,
            "errors": 0,
            "holistic_mean": holistic(metrics),
            "criteria": {key: metrics[key] for key in CRITERIA},
        }
    return out


def copy_file(src: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def rouge_mean_all(answer_path: Path) -> dict:
    """Mean ROUGE-L over every row. An empty answer scores 0 and stays in the mean."""
    rows = read_json(answer_path)
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{answer_path} has no rows")
    values = []
    for row in rows:
        if row.get("error"):
            raise SystemExit(f"{answer_path} has an error row")
        values.append(rouge_l(str(row.get("generated_answer") or ""), str(row.get("gold_answer") or "")))
    return {"n": len(values), "errors": 0, "rouge_l": sum(values) / len(values)}


def official_rouge(answer_path: Path) -> dict:
    rows = read_json(answer_path)
    values = []
    errors = 0
    for row in rows:
        if row.get("error") or not str(row.get("generated_answer") or "").strip():
            errors += 1
            continue
        values.append(rouge_l(row.get("generated_answer") or "", row.get("gold_answer") or ""))
    return {
        "n": len(values),
        "errors": errors,
        "rouge_l": (sum(values) / len(values)) if values else 0.0,
    }


def sonnet_status() -> dict:
    """31B Sonnet enters the release only after every arm is complete."""
    folder = RUNS / "anchored_rejudge/g31b/sonnet"
    done = latest_complete(folder)
    if done is not None:
        return {"reportable": True, "reason": "Complete seven-arm rescore."}
    scored = {arm: 0 for arm in ANCHORED["g31b_haiku"]}
    checkpoint = folder / "global_sensemaking_checkpoint.json"
    if checkpoint.is_file():
        payload = read_json(checkpoint)
        for name, block in payload.get("by_method", {}).items():
            scored[name] = int(block.get("global_questions_evaluated") or 0)
    return {
        "reportable": False,
        "reason": "A partial arm is not a score. Rebuild this release after the judge file is complete.",
        "questions_saved": scored,
    }


def require_close(got: float, expected: float, label: str) -> None:
    if round(got, 3) != expected:
        raise SystemExit(f"{label}: file mean {got:.6f} does not round to the reported {expected:.3f}")


def paired_vs_keo(path: Path) -> dict:
    """Bootstrap interval and Holm test of every other arm against KEO.

    The family is the six non-KEO arms in that judge file. Seed 1234 matches
    the appendix table in the manuscript.
    """
    arms, _sources = load_arms([], [str(path)])
    if "keo" not in arms:
        raise SystemExit(f"{path} has no keo arm")
    results = compare_all(
        arms,
        reference="keo",
        metrics=("overall",),
        n_boot=10_000,
        n_perm=10_000,
        seed=1234,
    )
    summary = compact_vs_reference(results, seed=1234)
    if summary["n"] != 83 or summary["family_size"] != 6:
        raise SystemExit(
            f"{path}: expected 83 questions and a family of 6, "
            f"got n={summary['n']} family={summary['family_size']}"
        )
    return summary


def add_grbench_healthcare(manifest: list) -> None:
    """Copy the node-type files. The combined graph is over GitHub's 100 MB limit."""
    src_dir = RUNS / "grbench/healthcare_graph"
    index_path = src_dir / "index.json"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path}")
    index = json.loads(index_path.read_text())
    dest_dir = OUT / "graphs" / "grbench_healthcare"
    dest_dir.mkdir(parents=True)
    for name in index["parts"]:
        payload = (src_dir / name).read_bytes()
        if len(payload) >= 50 * 1024 * 1024:
            raise SystemExit(f"{name} is {len(payload)} bytes, over the 50 MB split target")
        (dest_dir / name).write_bytes(payload)
        nodes = json.loads(payload)
        manifest.append({
            "path": f"graphs/grbench_healthcare/{name}",
            "role": f"GRBench healthcare graph, node type {name[:-5]} ({len(nodes)} nodes).",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })
    raw = index_path.read_bytes()
    (dest_dir / "index.json").write_bytes(raw)
    manifest.append({
        "path": "graphs/grbench_healthcare/index.json",
        "role": "GRBench healthcare graph, 47,031 nodes, split by node type. The other nine GRBench graphs were not used.",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    })


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    manifest = []

    def add(src_rel: str, dest_rel: str, role: str) -> None:
        src = RUNS / src_rel
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        digest = copy_file(src, OUT / dest_rel)
        manifest.append({
            "path": dest_rel,
            "role": role,
            "bytes": (OUT / dest_rel).stat().st_size,
            "sha256": digest,
        })

    add("haiku_e4b_keo/questions.json", "questions/sensemaking_83.json", "83 sensemaking questions used for every anchored rescore")
    add("main_graph/graph_labeled.gml", "graphs/control_labeled.gml", "100-record control graph with restored relation labels. 160 nodes, 128 edges.")
    add("main_graph/graph_labeled_stripped.gml", "graphs/control_labels_removed.gml", "Same endpoints and weights, every relation replaced by related_to.")
    add("main_graph/graph_supported.gml", "graphs/control_supported.gml", "37 edges whose endpoints both occur in the source record.")
    add("main_graph/edge_support.json", "graphs/edge_support.json", "Per-edge support of the control graph against the source records.")
    add_grbench_healthcare(manifest)
    add("grbench/questions/healthcare.json", "questions/grbench_healthcare.json", "60 GRBench healthcare questions. Gold answers are neighbor lists.")
    add("graphrag_bench/medical_corpus.json", "benchmarks/medical_corpus.json", "GraphRAG-Bench medical document used by the homemade runs and the official programs.")
    add("graphrag_bench/medical_questions.json", "benchmarks/medical_questions.json", "GraphRAG-Bench medical questions. Official runs use the same 60 ids as the homemade low split.")

    scores = {
        "description": "Headline numbers recomputed from the files in this release. A nonsignificant gap is not equivalence. Official program scores are not the homemade retrieval scores.",
        "anchored_rescore": {
            "replaces_published_tables": True,
            "briefing_result": "Anchored rescore. The pre-anchor matrices are the setup, not the briefing result.",
            "rubric": "mean of five holistic criteria on 83 questions",
            "g31b_sonnet": sonnet_status(),
            "runs": {},
        },
        "official_programs": {},
        "this_paper_retrieval": {},
        "phi4_followup": {},
    }

    for key, folder in ANCHORED_FILES.items():
        src = latest_complete(RUNS / folder)
        if src is None:
            raise SystemExit(f"no complete evaluation in {folder}")
        means = arm_means(src)
        for arm, expected in ANCHORED[key].items():
            require_close(means[arm]["holistic_mean"], expected, f"{key} {arm}")
        dest = f"judges/anchored/{key}.json"
        add(str(src.relative_to(RUNS)), dest, f"Complete anchored judge file for {key}. This is the briefing result.")
        stack = key.rsplit("_", 1)[0]
        add(f"anchored_rejudge/{stack}/answers.json", f"answers/anchored/{stack}.json", f"Published answer file rescored for {stack}.")
        scores["anchored_rescore"]["runs"][key] = {
            "reportable": True,
            "source": dest,
            "means": {arm: round(row["holistic_mean"], 3) for arm, row in means.items()},
            "means_full": {arm: row["holistic_mean"] for arm, row in means.items()},
            "paired_vs_keo": paired_vs_keo(src),
        }

    sonnet_src = latest_complete(RUNS / "anchored_rejudge/g31b/sonnet")
    if sonnet_src is not None:
        means = arm_means(sonnet_src)
        dest = "judges/anchored/g31b_sonnet.json"
        add(str(sonnet_src.relative_to(RUNS)), dest, "Complete anchored Gemma-4 31B Sonnet file. This is the briefing result.")
        add("anchored_rejudge/g31b/answers.json", "answers/anchored/g31b.json", "Published answer file rescored for g31b.")
        scores["anchored_rescore"]["runs"]["g31b_sonnet"] = {
            "reportable": True,
            "source": dest,
            "means": {arm: round(row["holistic_mean"], 3) for arm, row in means.items()},
            "means_full": {arm: row["holistic_mean"] for arm, row in means.items()},
            "paired_vs_keo": paired_vs_keo(sonnet_src),
        }
        scores["anchored_rescore"]["g31b_sonnet"] = {
            "reportable": True,
            "reason": "Complete seven-arm rescore.",
        }

    # The answer copy above repeats the same file for haiku/sonnet/gpt. Deduplicate the manifest.
    seen = set()
    deduped = []
    for item in manifest:
        if item["path"] in seen:
            continue
        seen.add(item["path"])
        deduped.append(item)
    manifest = deduped

    official_specs = {
        "graphrag": {
            "summary": "official/graphrag_medical/summary.json",
            "answers": {
                "basic": "official/graphrag_medical/answers/basic.json",
                "local": "official/graphrag_medical/answers/local.json",
                "global": "official/graphrag_medical/answers/global.json",
            },
            "note": "GraphRAG 3.3.0. Its own retrieval, not the 1,800-character cap.",
        },
        "lightrag": {
            "summary": "official/lightrag/summary.json",
            "answers": {
                "naive": "official/lightrag/answers/naive.json",
                "local": "official/lightrag/answers/local.json",
                "global": "official/lightrag/answers/global.json",
                "hybrid": "official/lightrag/answers/hybrid.json",
            },
            "note": "LightRAG 1.5.8. Its own retrieval, not the 1,800-character cap. Not the homemade theme split.",
        },
    }
    for system, spec in official_specs.items():
        add(spec["summary"], f"official/{system}/summary.json", spec["note"])
        recomputed = {}
        for mode, rel in spec["answers"].items():
            add(rel, f"official/{system}/answers/{mode}.json", f"Official {system} {mode} answers, 60 questions.")
            recomputed[mode] = official_rouge(RUNS / rel)
            recorded = read_json(RUNS / spec["summary"])["rouge_l"][mode]["rouge_l"]
            if abs(recomputed[mode]["rouge_l"] - recorded) > 1e-12:
                raise SystemExit(f"{system} {mode} rouge drifted: {recomputed[mode]['rouge_l']} vs {recorded}")
            if recomputed[mode]["errors"] != 0 or recomputed[mode]["n"] != 60:
                raise SystemExit(f"{system} {mode} is not 60 clean answers")
        scores["official_programs"][system] = {
            "reportable": True,
            "note": spec["note"],
            "rouge_l": {mode: round(row["rouge_l"], 3) for mode, row in recomputed.items()},
            "rouge_l_full": {mode: row["rouge_l"] for mode, row in recomputed.items()},
        }

    homemade = {
        "graphrag_bench_280": {
            "dirs": {
                "gpt-5.6-luna": "graphrag_bench/protocol_edges",
                "phi4": "graphrag_bench/protocol_edges_phi4",
                "gemma4_31b": "graphrag_bench/protocol_edges_g31b",
            },
            "files": ("summary.json", "text.json", "graph.json", "graph_shuffled.json"),
            "note": "This paper's retrieval, 280-character chunks, 1,800-character budget. A neighbor fits. Not the GraphRAG program.",
            "reportable_as_graph_test": True,
        },
        "graphrag_bench_900_not_a_graph_test": {
            "dirs": {
                "gpt-5.6-luna": "graphrag_bench/protocol",
                "phi4": "graphrag_bench/protocol_phi4",
            },
            "files": ("summary.json", "text.json", "graph.json", "graph_shuffled.json"),
            "note": "900-character chunks fill the 1,800-character budget before any neighbor is added. Not a graph test. Do not cite these as the graph comparison.",
            "reportable_as_graph_test": False,
        },
        "lightrag_style": {
            "dirs": {
                "gpt-5.6-luna": "graphrag_bench/lightrag",
                "phi4": "graphrag_bench/lightrag_phi4",
                "gemma4_31b": "graphrag_bench/lightrag_g31b",
            },
            "files": ("summary.json", "low.json", "high.json", "hybrid.json", "hybrid_shuffled.json"),
            "note": "Specific chunks, nearest theme, both, and the theme reassigned. Not the LightRAG program.",
            "reportable_as_graph_test": False,
        },
        "grbench_healthcare": {
            "dirs": {
                "gpt-5.6-luna": "grbench/healthcare",
                "phi4": "grbench/healthcare_phi4",
                "gemma4_31b": "grbench/healthcare_g31b",
            },
            "files": ("summary.json", "text.json", "graph.json", "graph_shuffled.json"),
            "note": "Node names, real edges, rewired edges. Gold is the neighbor list. Not Graph-CoT.",
            "reportable_as_graph_test": True,
        },
    }
    for name, spec in homemade.items():
        block = {"note": spec["note"], "reportable_as_graph_test": spec["reportable_as_graph_test"], "models": {}}
        for model, folder in spec["dirs"].items():
            for filename in spec["files"]:
                add(f"{folder}/{filename}", f"benchmarks/{name}/{model}/{filename}", spec["note"])
            summary = read_json(RUNS / folder / "summary.json")
            full = {}
            answer_files = {}
            for filename in spec["files"]:
                if filename == "summary.json":
                    continue
                mode = filename[:-5]
                recorded = summary["rouge_l"][mode]["rouge_l"]
                recomputed = rouge_mean_all(RUNS / folder / filename)
                if abs(recomputed["rouge_l"] - recorded) > 1e-9 or recomputed["n"] != 60 or recomputed["errors"]:
                    raise SystemExit(f"{folder}/{filename} rouge does not match its summary")
                full[mode] = recomputed["rouge_l"]
                answer_files[mode] = f"benchmarks/{name}/{model}/{filename}"
            block["models"][model] = {
                "rouge_l": {mode: round(value, 3) for mode, value in full.items()},
                "rouge_l_full": full,
                "answer_files": answer_files,
            }
        scores["this_paper_retrieval"][name] = block

    followup_dirs = [
        "phi4_labeled",
        "phi4_stripped",
        "phi4_shuffled",
        "phi4_closed_book",
        "phi4_supported",
        "phi4_supported_shuffle",
        "main_graph/phi4_labeled",
        "main_graph/phi4_stripped",
        "main_graph/phi4_labeled_shuffle",
        "main_graph/phi4_labeled_shuffle_s29",
        "main_graph/phi4_labeled_shuffle_s47",
    ]
    for folder in followup_dirs:
        add(f"{folder}/answers.json", f"answers/phi4_followup/{folder.replace('/', '__')}.json", "Phi-4 answers for a follow-up graph condition.")
        judges = {}
        base = RUNS / folder
        for judge_name in ("haiku", "sonnet", "gpt"):
            judge_dir = base / judge_name
            if not judge_dir.is_dir():
                continue
            src = latest_complete(judge_dir)
            if src is None:
                continue
            means = arm_means(src)
            dest = f"judges/phi4_followup/{folder.replace('/', '__')}__{judge_name}.json"
            add(str(src.relative_to(RUNS)), dest, f"Complete judge file for {folder} under {judge_name}.")
            judges[judge_name] = {arm: round(row["holistic_mean"], 3) for arm, row in means.items()}
        scores["phi4_followup"][folder] = judges

    # Secret scan of the release, not of the source tree.
    banned = ("/Users/", "jonathankarr", "sk-proj-", "sk-ant-", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
    for path in OUT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".gml", ".md", ".csv", ".txt"}:
            continue
        text = path.read_text(errors="ignore")
        for token in banned:
            if token in text:
                raise SystemExit(f"{path.relative_to(OUT)} contains {token}")

    pending = scores["anchored_rescore"]["g31b_sonnet"]
    scores["release"] = {
        "final": pending.get("reportable") is True,
        "refresh": "python3 keo/sensemaking_QA/build_data_release.py",
        "note": "This snapshot includes the finished Gemma-4 31B Sonnet rescore. The builder replaces this directory. Do not hand-edit scores.json.",
    }
    write_anchored_csv(OUT / "anchored_means.csv", scores)
    write_anchored_paired_csv(OUT / "anchored_paired.csv", scores)
    write_json(OUT / "scores.json", scores)
    write_json(OUT / "manifest.json", {"files": manifest})
    (OUT / "README.md").write_text(readme(scores))
    (OUT / "verify_release.py").write_text(VERIFY)
    sums = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            sums.append(f"{digest}  {path.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"Wrote {OUT}")
    print(f"files {len(manifest)}  bytes {sum(item['bytes'] for item in manifest)}")


def write_anchored_csv(path: Path, scores: dict) -> None:
    arms = ("textchunkrag", "keo", "chunk_tok", "chunk_sum", "chunk_dedup", "keo_shuf", "keo_norel")
    lines = ["run," + ",".join(arms)]
    for key, run in scores["anchored_rescore"]["runs"].items():
        lines.append(key + "," + ",".join(f"{run['means'][arm]:.3f}" for arm in arms))
    path.write_text("\n".join(lines) + "\n")


def write_anchored_paired_csv(path: Path, scores: dict) -> None:
    """One row per arm other than KEO. Delta is that arm minus KEO."""
    lines = ["run,arm,mean,delta,ci_lo,ci_hi,p,p_holm,detected"]
    for key, run in scores["anchored_rescore"]["runs"].items():
        paired = run.get("paired_vs_keo") or {}
        for arm, row in paired.get("arms", {}).items():
            lo, hi = row["ci95"]
            lines.append(
                f"{key},{arm},{row['mean']:.3f},{row['delta']:+.3f},"
                f"{lo:+.3f},{hi:+.3f},{row['p']:.4f},{row['p_holm']:.4f},{str(row['detected']).lower()}"
            )
    path.write_text("\n".join(lines) + "\n")


def anchored_table(scores: dict) -> str:
    arms = (
        ("textchunkrag", "Text"),
        ("keo", "KEO"),
        ("chunk_tok", "Length-matched"),
        ("chunk_sum", "Summaries"),
        ("chunk_dedup", "Dedup"),
        ("keo_shuf", "Shuffle"),
        ("keo_norel", "Labels removed"),
    )
    labels = {
        "e4b_haiku": "E4B Haiku",
        "e4b_sonnet": "E4B Sonnet",
        "e4b_gpt": "E4B GPT",
        "phi4_haiku": "Phi-4 Haiku",
        "phi4_sonnet": "Phi-4 Sonnet",
        "phi4_gpt": "Phi-4 GPT",
        "g31b_haiku": "Gemma-4 31B Haiku",
        "g31b_gpt": "Gemma-4 31B GPT",
        "g31b_sonnet": "Gemma-4 31B Sonnet",
    }
    header = "| Run | " + " | ".join(label for _, label in arms) + " |"
    rule = "| --- | " + " | ".join("---" for _ in arms) + " |"
    rows = []
    for key, run in scores["anchored_rescore"]["runs"].items():
        cells = " | ".join(f"{run['means'][arm]:.3f}" for arm, _ in arms)
        rows.append(f"| {labels.get(key, key)} | {cells} |")
    return "\n".join([header, rule, *rows])


def followup_lines(scores: dict) -> str:
    lines = []
    for folder, judges in scores["phi4_followup"].items():
        bits = []
        for judge, means in judges.items():
            shown = ", ".join(f"{arm} {value:.3f}" for arm, value in means.items())
            bits.append(f"{judge}: {shown}")
        lines.append(f"- `{folder}` — " + "; ".join(bits))
    return "\n".join(lines)


def readme(scores: dict) -> str:
    official = scores["official_programs"]
    g = official["graphrag"]["rouge_l"]
    light = official["lightrag"]["rouge_l"]
    edges = scores["this_paper_retrieval"]["graphrag_bench_280"]["models"]["gpt-5.6-luna"]["rouge_l"]
    sonnet = scores["anchored_rescore"]["g31b_sonnet"]
    if sonnet.get("reportable"):
        sonnet_line = "Gemma-4 31B Sonnet is complete and is in the table above."
        snapshot = "This directory is the final anchored release."
    else:
        saved = sonnet.get("questions_saved") or {}
        saved_bits = ", ".join(f"{arm} {count}/83" for arm, count in saved.items() if count)
        sonnet_line = (
            "Gemma-4 31B Sonnet is not a score yet"
            + (f" ({saved_bits} saved)" if saved_bits else "")
            + ". Rebuild after that judge file is complete. The partial checkpoint is not shipped."
        )
        snapshot = "This directory is a snapshot. Gemma-4 31B Sonnet is the cell still open."
    return f"""# KEO data release

Anonymous reproducibility package for a controlled comparison of graph context and text-chunk context under a matched budget. KEO is the local pipeline the protocol is run on. This package does not claim that the graph beats GraphRAG or LightRAG.

{snapshot}

Check the files with no API key:

```bash
python3 verify_release.py
```

That recomputes every anchored mean, every official ROUGE-L score, and every homemade benchmark score from the shipped answer and judge files, then checks `SHA256SUMS`.

When the last judge finishes, rebuild from the repository root. The command replaces this directory. Do not hand-edit `scores.json`.

```bash
python3 keo/sensemaking_QA/build_data_release.py
```

## What is a score

A row in `scores.json` is reportable only when `reportable` is true. A benchmark is a graph test only when `reportable_as_graph_test` is true.

- `benchmarks/graphrag_bench_900_not_a_graph_test/` used 900-character chunks. Two chunks fill the 1,800-character budget before any neighbor is added. It is kept so the failed pass is visible. It is not the graph result.
- {sonnet_line}

The anchored means are the briefing result in the paper. The pre-anchor matrices are the setup. `anchored_means.csv` is the same table as below. `anchored_paired.csv` is each other arm minus KEO, with a bootstrap 95% interval and a Holm test across the six non-KEO arms. A gap is detected only when `detected` is true. The detected length-matched gaps in the finished files are E4B under Haiku and Gemma-4 31B under GPT.

## Anchored rescore

Holistic mean of five criteria, 83 questions, no failed questions: global perspective, theme identification, synthesis quality, strategic value, and pattern recognition.

{anchored_table(scores)}

GPT is gpt-5.6-luna, a third judge on the anchored files. It is scored separately from Haiku and Sonnet and is not pooled with them.

## Official programs

GraphRAG 3.3.0 and LightRAG 1.5.8 use their own retrieval, not the 1,800-character cap. The answer model is gpt-5.6-luna. ROUGE-L on 60 questions, no failed answers.

| Program | basic or naive | local | global | hybrid |
| --- | --- | --- | --- | --- |
| GraphRAG 3.3.0 | {g['basic']} | {g['local']} | {g['global']} | |
| LightRAG 1.5.8 | {light['naive']} | {light['local']} | {light['global']} | {light['hybrid']} |

LightRAG hybrid is the program's combined entity and relation query. It is not the homemade theme split in `benchmarks/lightrag_style/`.

## This paper's retrieval

Same medical questions and a 1,800-character budget. With 280-character chunks under gpt-5.6-luna, text / neighborhood / rewired is {edges['text']} / {edges['graph']} / {edges['graph_shuffled']}. Text leads. Phi-4 and Gemma-4 31B are in `scores.json` under `this_paper_retrieval`.

On GRBench healthcare the gold string is the neighbor list. Real edges raise ROUGE-L, and rewiring the endpoints removes the gain. The other nine GRBench graphs were not used. Questions are `questions/grbench_healthcare.json`. The graph is `graphs/grbench_healthcare/`, one JSON file per node type, listed in `index.json`.

## Phi-4 follow-up

These are later graph conditions, not the anchored rescore of the published files.

{followup_lines(scores)}

## Layout

| Path | Contents |
| --- | --- |
| `questions/` | 83 sensemaking questions, and the 60 GRBench healthcare questions |
| `graphs/` | Control graph, label-removed copy, 37-edge supported copy, GRBench healthcare graph split by node type |
| `answers/anchored/` | Published answer files that the anchored judges scored |
| `judges/anchored/` | One complete judge file per finished run |
| `official/` | GraphRAG 3.3.0 and LightRAG 1.5.8 answers |
| `benchmarks/` | Homemade retrieval answers. The 900-character folder is not a graph test |
| `scores.json` | Every headline number, full precision and rounded |
| `SHA256SUMS` | Hash of every shipped file except this list |

## Sources

The sensemaking questions are derived from public FAA narratives in OMIn. The medical document and questions are the public GraphRAG-Bench medical split. The healthcare graph is the public GRBench healthcare graph. No annotator names, passwords, or private maintenance text are included.

## Not in this release

API keys, annotator passwords, the second annotator's severity labels, index caches, and the LightRAG or GraphRAG vector stores. Those caches are not needed to check the scores.
"""


VERIFY = '''#!/usr/bin/env python3
"""Recompute the release scores from the shipped files. No API key."""

import hashlib
import json
import sys
from pathlib import Path

CRITERIA = (
    "global_perspective",
    "theme_identification",
    "synthesis_quality",
    "strategic_value",
    "pattern_recognition",
)


def tokens(text):
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text or "").split() if t]


def rouge_l(prediction, gold):
    pred, ref = tokens(prediction), tokens(gold)
    if not pred or not ref:
        return 0.0
    prev = [0] * (len(ref) + 1)
    for tok in pred:
        cur = [0]
        for j, rtok in enumerate(ref, start=1):
            cur.append(prev[j - 1] + 1 if tok == rtok else max(prev[j], cur[-1]))
        prev = cur
    lcs = prev[-1]
    prec, rec = lcs / len(pred), lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def main():
    root = Path(__file__).resolve().parent
    scores = json.loads((root / "scores.json").read_text())
    for key, run in scores["anchored_rescore"]["runs"].items():
        payload = json.loads((root / run["source"]).read_text())
        if payload.get("complete") is not True:
            sys.exit(f"{key} is not complete")
        for arm, expected in run["means_full"].items():
            block = payload["by_method"][arm]
            metrics = block["global_metrics"]
            got = sum(metrics[name] for name in CRITERIA) / 5
            if abs(got - expected) > 1e-12 or metrics.get("total_evaluated") != 83:
                sys.exit(f"{key} {arm} failed verification")
    for system, spec in scores["official_programs"].items():
        for mode, expected in spec["rouge_l_full"].items():
            rows = json.loads((root / "official" / system / "answers" / f"{mode}.json").read_text())
            values = []
            for row in rows:
                if row.get("error") or not str(row.get("generated_answer") or "").strip():
                    sys.exit(f"{system} {mode} has an error row")
                values.append(rouge_l(row["generated_answer"], row["gold_answer"]))
            got = sum(values) / len(values)
            if len(values) != 60 or abs(got - expected) > 1e-12:
                sys.exit(f"{system} {mode} rouge failed verification")
    for bench, block in scores["this_paper_retrieval"].items():
        for model, spec in block["models"].items():
            for mode, expected in spec["rouge_l_full"].items():
                rows = json.loads((root / spec["answer_files"][mode]).read_text())
                values = [rouge_l(str(row.get("generated_answer") or ""), str(row.get("gold_answer") or "")) for row in rows if not row.get("error")]
                if len(values) != 60 or abs(sum(values) / len(values) - expected) > 1e-9:
                    sys.exit(f"{bench} {model} {mode} rouge failed verification")
    anchored = scores["anchored_rescore"]
    if anchored.get("replaces_published_tables") is not True:
        sys.exit("anchored rescore must be marked as the briefing result")
    for key in ("phi4_gpt", "g31b_gpt"):
        if key not in anchored.get("runs", {}):
            sys.exit(f"{key} is missing from the anchored release")
    sonnet = anchored["g31b_sonnet"]
    sonnet_file = root / "judges" / "anchored" / "g31b_sonnet.json"
    if sonnet.get("reportable") and not sonnet_file.is_file():
        sys.exit("31B Sonnet is marked reportable but the judge file is missing")
    if not sonnet.get("reportable") and sonnet_file.is_file():
        sys.exit("partial 31B Sonnet file must not be shipped")
    listed = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    for rel, digest in listed.items():
        got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if got != digest:
            sys.exit(f"checksum mismatch: {rel}")
    print("OK: means, ROUGE-L, and checksums match the shipped files")


if __name__ == "__main__":
    main()
'''


if __name__ == "__main__":
    main()
