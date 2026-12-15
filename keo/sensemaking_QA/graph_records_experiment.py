#!/usr/bin/env python3
"""Same graph selection, different form: entity lists versus the records behind them.

On GraphRAG-Bench medical the graph arm passes prose passages and the source
check shows no chunk lead. On OMIn the graph arm passes a path, component
summaries, and short record previews, and chunks lead. This tests that
contrast inside OMIn with one answerer, one runtime, one budget:

  keo            published KEO prompt (path + components + three record previews)
  chunk_tok      similarity-selected records at KEO's per-question budget
  graph_records  the same budget filled with the full source narratives that
                 mention the entities in KEO's retained path, ranked by how
                 many of them they mention, in the chunk arm's prompt
  pool_similarity the graph's source narratives ranked by embedding similarity to
                 the question, same budget and prompt (separates the graph's
                 100-record pool from its selection within that pool)

graph_records vs chunk_tok changes only which records are selected.
graph_records vs keo keeps the graph's selection and changes the form (and the
prompt wording, which names the graph only in the KEO arm).

Every prompt is captured, and the source card is the context block of that
prompt, so the judge reads exactly what the answerer read.

    python graph_records_experiment.py generate   (needs the local E4B server)
    python graph_records_experiment.py generate_pool
    GRAPH_SCALE=500 python graph_records_experiment.py ...   (the cumulative 500-record graph)
    python graph_records_experiment.py judge      (needs OPENROUTER_API_KEY)
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNS = HERE / "revision_runs"
SCALE = os.getenv("GRAPH_SCALE", "100")
KG_ROOT = HERE.parent / "kg/output/kg_llm/gpt4o_with_nodes_batches"
if SCALE == "100":
    OUT = RUNS / "graph_records_form"
    KG = KG_ROOT / "100/gpt4o_withprevnodes_100_with_entity_mentions_fixed.gml"
    SOURCE = REPO / "OMIn_dataset/data/FAA_data/FAA_sample_100.csv"
else:
    OUT = RUNS / f"graph_records_form_{SCALE}"
    KG = KG_ROOT / f"cum_{SCALE}/gpt4o_withprevnodes_cum_{SCALE}_with_entity_mentions_fixed.gml"
    SOURCE = KG_ROOT / f"cum_{SCALE}/gpt4o_withprevnodes_cum_{SCALE}.csv"
MODEL = "mlx-community/gemma-4-E4B-it-qat-4bit"
BASE_URL = "http://127.0.0.1:8000/v1"
ARMS = ("keo", "chunk_tok", "graph_records", "pool_similarity")


def questions() -> List[Dict]:
    return [q for q in json.loads((RUNS / "e4b_closed_book" / "questions.json").read_text()) if q.get("type") != "actionable"]


def context_block(prompt: str, arm: str) -> str:
    if arm == "keo":
        start = prompt.index("Knowledge Graph-Based Context")
    else:
        start = prompt.index("Possibly Related Aviation Maintenance Records:")
    end = prompt.index("\n\nProvide a", start)
    return prompt[start:end].strip()


def ranked_records(names: List[str], narratives: List[str], budget: int) -> Tuple[str, int]:
    def hits(text: str) -> int:
        low = text.lower()
        return sum(1 for n in names if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", low))

    scored = sorted(((hits(t), i) for i, t in enumerate(narratives)), key=lambda x: (-x[0], x[1]))
    return fill_records([i for score, i in scored if score > 0], narratives, budget)


def fill_records(order: List[int], narratives: List[str], budget: int) -> Tuple[str, int]:
    lines: List[str] = []
    used = 0
    for i in order:
        line = f"- NARRATIVE: {narratives[i].strip()}"
        if used + len(line) + 1 > budget:
            room = budget - used - 1
            if room > 80:
                lines.append(line[:room])
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines), len(lines)


def generate() -> None:
    sys.path.insert(0, str(HERE))
    from answer_generator import SensemakingAnswerGenerator
    from data_analyzer import AviationDataAnalyzer

    analyzer = AviationDataAnalyzer({
        "maintenance_remaining": str(REPO / "OMIn_dataset/data/FAA_data/sampled_for_kg/Maintenance_remaining_for_questions.csv"),
        "aircraft_annotation": str(REPO / "OMIn_dataset/data/MaintNet_data/Aircraft_Annotation_DataFile.csv"),
    })
    analyzer.load_datasets()
    datasets = analyzer.datasets
    narratives = pd.read_csv(SOURCE)["c119"].fillna("").astype(str).tolist()
    qs = questions()
    OUT.mkdir(parents=True, exist_ok=True)

    prompts: Dict[Tuple[str, str], str] = {}
    lock = threading.Lock()
    current = {"arm": ""}

    def make(match_budget: bool):
        gen = SensemakingAnswerGenerator(
            "EMPTY", model=MODEL, provider="local", base_url=BASE_URL, embedding_backend="local",
            use_mst=True, emit_evidence=True, use_completion_cache=False,
            match_context_budget=match_budget,
        )
        gen.load_knowledge_graph(str(KG))
        original = gen._create_chat_completion

        def capture(messages, *args, **kwargs):
            prompt = messages[-1]["content"]
            question = re.search(r"Question: (.*)\n", prompt).group(1).strip()
            with lock:
                prompts[(current["arm"], question)] = prompt
            return original(messages, *args, **kwargs)

        gen._create_chat_completion = capture
        return gen

    results: Dict[str, List[Dict]] = {}
    current["arm"] = "keo"
    keo_gen = make(False)
    results["keo"] = keo_gen.generate_graphrag_answers(qs, datasets, method_label="keo")

    current["arm"] = "chunk_tok"
    chunk_gen = make(True)
    results["chunk_tok"] = chunk_gen.generate_textchunkrag_answers(qs, datasets, method_label="chunk_tok")

    current["arm"] = "graph_records"
    rec_gen = make(True)
    fills: Dict[str, Dict] = {}

    retrieval_lock = threading.Lock()

    def graph_selected(question, ds, default_chars, **_):
        # _last_evidence is shared generator state; KEO_GEN_WORKERS > 1 would interleave it.
        with retrieval_lock:
            budget = rec_gen.keo_context_chars(question, ds)
            saved = rec_gen._last_evidence
            rec_gen._retrieve_graph_context(question, 3, 10)
            triples = (rec_gen._last_evidence or {}).get("triples") or []
            rec_gen._last_evidence = saved
        names = sorted({str(t.get(k) or "").strip().lower() for t in triples for k in ("head", "tail")} - {""})
        names = [n for n in names if len(n) >= 4]
        text, n = ranked_records(names, narratives, budget)
        fills[question] = {"budget": budget, "chars": len(text), "records": n, "entities": len(names)}
        return text, budget, n

    rec_gen._chunk_context_for = graph_selected
    results["graph_records"] = rec_gen.generate_textchunkrag_answers(qs, datasets, method_label="graph_records")

    rows = []
    for q in qs:
        row = {"question_id": q["id"], "question": q["question"], "question_type": q.get("type"), "question_category": q.get("category")}
        for arm in results:
            ans = next((a for a in results[arm] if a.get("question_id") == q["id"]), None)
            prompt = prompts.get((arm, q["question"].strip()))
            if ans and prompt:
                row[f"{arm}_answer"] = {"answer": ans.get("answer") or "", "evidence": {"chunks": [context_block(prompt, arm)]}}
        row["graph_records_fill"] = fills.get(q["question"])
        rows.append(row)
    (OUT / "answers.json").write_text(json.dumps(rows, indent=1))
    meta = {"answer_model": MODEL, "runtime": "mlx-lm 0.32.2, thinking disabled", "n_questions": len(rows),
            "kg": str(KG.name), "source_records": SOURCE.name}
    (OUT / "answers_meta.json").write_text(json.dumps(meta, indent=2))
    have = {arm: sum(1 for r in rows if r.get(f"{arm}_answer")) for arm in ARMS}
    print("answers with captured context:", have)


def generate_pool() -> None:
    """Add pool_similarity: the graph's source narratives ranked by similarity to the question."""
    sys.path.insert(0, str(HERE))
    import numpy as np
    from answer_generator import SensemakingAnswerGenerator
    from data_analyzer import AviationDataAnalyzer

    analyzer = AviationDataAnalyzer({
        "maintenance_remaining": str(REPO / "OMIn_dataset/data/FAA_data/sampled_for_kg/Maintenance_remaining_for_questions.csv"),
        "aircraft_annotation": str(REPO / "OMIn_dataset/data/MaintNet_data/Aircraft_Annotation_DataFile.csv"),
    })
    analyzer.load_datasets()
    narratives = pd.read_csv(SOURCE)["c119"].fillna("").astype(str).tolist()
    rows = json.loads((OUT / "answers.json").read_text())
    budgets = {r["question"]: r["graph_records_fill"]["budget"] for r in rows}

    gen = SensemakingAnswerGenerator(
        "EMPTY", model=MODEL, provider="local", base_url=BASE_URL, embedding_backend="local",
        use_mst=True, use_completion_cache=False, match_context_budget=True,
    )

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / (np.linalg.norm(v) or 1.0)

    matrix = np.stack([unit(gen._get_embedding_cached(t.strip() or " ")) for t in narratives])
    prompts: Dict[str, str] = {}
    lock = threading.Lock()
    original = gen._create_chat_completion

    def capture(messages, *args, **kwargs):
        prompt = messages[-1]["content"]
        with lock:
            prompts[re.search(r"Question: (.*)\n", prompt).group(1).strip()] = prompt
        return original(messages, *args, **kwargs)

    def pool_selected(question, ds, default_chars, **_):
        sims = matrix @ unit(gen._get_embedding_cached(question))
        order = [int(i) for i in np.argsort(-sims) if narratives[int(i)].strip()]
        text, n = fill_records(order, narratives, budgets[question])
        return text, budgets[question], n

    gen._create_chat_completion = capture
    gen._chunk_context_for = pool_selected
    done = {r["question_id"] for r in rows if r.get("pool_similarity_answer")}
    qs = [q for q in questions() if q["id"] not in done]
    print(f"pool_similarity remaining {len(qs)} of {len(rows)}", flush=True)
    answers = gen.generate_textchunkrag_answers(qs, analyzer.datasets, method_label="pool_similarity") if qs else []
    gen._save_cache()
    by_id = {a.get("question_id"): a for a in answers}
    for r in rows:
        prompt = prompts.get(r["question"].strip())
        ans = by_id.get(r["question_id"])
        if ans and prompt:
            r["pool_similarity_answer"] = {"answer": ans.get("answer") or "",
                                           "evidence": {"chunks": [context_block(prompt, "pool_similarity")]}}
    (OUT / "answers.json").write_text(json.dumps(rows, indent=1))
    print("pool_similarity answers:", sum(1 for r in rows if r.get("pool_similarity_answer")))


def judge() -> None:
    from grounded_judge import judge_file
    from run_xfamily_source_check import MODEL as JUDGE_MODEL, OpenRouterJudge, diff, per_question, pooled

    judge_dir = OUT / JUDGE_MODEL.replace("/", "_")
    judge_dir.mkdir(parents=True, exist_ok=True)
    j = OpenRouterJudge(JUDGE_MODEL)
    present = json.loads((OUT / "answers.json").read_text())[0]
    arms = [arm for arm in ARMS if f"{arm}_answer" in present]
    for arm in arms:
        doc = judge_file(str(OUT / "answers.json"), str(judge_dir / f"{arm}.json"), j, field=f"{arm}_answer")
        print(arm, "scored", doc["n_scored"], "parse errors", doc.get("n_parse_error"), flush=True)
    tables = {arm: per_question(judge_dir / f"{arm}.json") for arm in arms}
    rows = {r["question_id"]: r for r in json.loads((OUT / "answers.json").read_text())}
    summary = {"judge": JUDGE_MODEL, "arms": {}, "contrasts": {}}
    for arm, t in tables.items():
        ids = sorted(t)
        words = [len(rows[q][f"{arm}_answer"]["answer"].split()) for q in ids]
        summary["arms"][arm] = {
            "n_questions": len(ids),
            "support_rate": round(pooled(t, ids), 3),
            "supported_per_answer": round(sum(sum(t[q]) for q in ids) / len(ids), 2),
            "unsupported_per_answer": round(sum(len(t[q]) - sum(t[q]) for q in ids) / len(ids), 2),
            "median_words": sorted(words)[len(words) // 2],
        }
    summary["contrasts"]["chunk_tok_minus_keo"] = diff(tables["keo"], tables["chunk_tok"])
    summary["contrasts"]["graph_records_minus_keo"] = diff(tables["keo"], tables["graph_records"])
    summary["contrasts"]["chunk_tok_minus_graph_records"] = diff(tables["graph_records"], tables["chunk_tok"])
    if "pool_similarity" in tables:
        summary["contrasts"]["pool_similarity_minus_graph_records"] = diff(tables["graph_records"], tables["pool_similarity"])
        summary["contrasts"]["chunk_tok_minus_pool_similarity"] = diff(tables["pool_similarity"], tables["chunk_tok"])
    fills = [r["graph_records_fill"] for r in rows.values() if r.get("graph_records_fill")]
    summary["graph_records_fill"] = {
        "median_share_of_budget": sorted(f["chars"] / max(1, f["budget"]) for f in fills)[len(fills) // 2],
        "median_records": sorted(f["records"] for f in fills)[len(fills) // 2],
    }
    (judge_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"generate": generate, "generate_pool": generate_pool, "judge": judge}[sys.argv[1] if len(sys.argv) > 1 else "generate"]()
