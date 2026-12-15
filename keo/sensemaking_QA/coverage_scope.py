#!/usr/bin/env python3
"""Which records the chunk arm can retrieve, and which built the control graph.

The published chunk runs left corpus_csv empty, so they use the default
remaining-file path in generate_ablation_answers.py. That file is the
complement of the five 100-record KG samples. The control graph is the
100-record GPT-4o extract. This script counts the files and checks whether
the graph's source ids sit in a sample or in the remaining file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "OMIn_dataset/data/FAA_data/sampled_for_kg"
GRAPH_ROWS = (
    ROOT
    / "keo/kg/output/kg_llm/gpt4o_with_nodes_batches/100"
    / "gpt4o_withprevnodes_100.csv"
)
OUT = Path(__file__).resolve().parent / "revision_runs" / "coverage_scope.json"


def ids_of(path: Path) -> set:
    frame = pd.read_csv(path, usecols=["c5"], dtype=str)
    return set(frame["c5"].dropna().astype(str))


def graph_source_ids(path: Path) -> set:
    """Record ids in the CSV the 100-record GPT-4o extract was built from."""
    return ids_of(path)


def main() -> None:
    samples = {
        path.name: ids_of(path)
        for path in sorted(SAMPLE_DIR.glob("Maintenance_sample_100_*.csv"))
    }
    remaining = ids_of(SAMPLE_DIR / "Maintenance_remaining_for_questions.csv")
    sampled = set().union(*samples.values()) if samples else set()
    sources = graph_source_ids(GRAPH_ROWS)
    by_sample = {
        name: len(sources & ids) for name, ids in samples.items()
    }
    annotation = ROOT / "OMIn_dataset/data/MaintNet_data/Aircraft_Annotation_DataFile.csv"
    annotation_cols = list(pd.read_csv(annotation, nrows=0).columns)
    chunk_text_cols = ("c119", "narrative", "text", "content", "description")
    report = {
        "chunk_default": "Maintenance_remaining_for_questions.csv",
        "annotation_loaded": annotation.name,
        "annotation_adds_chunks": any(col in annotation_cols for col in chunk_text_cols),
        "remaining_records": len(remaining),
        "sampled_records": len(sampled),
        "sample_files": {name: len(ids) for name, ids in samples.items()},
        "sample_remaining_overlap": len(sampled & remaining),
        "graph_source_ids": len(sources),
        "graph_ids_in_samples": len(sources & sampled),
        "graph_ids_in_remaining": len(sources & remaining),
        "graph_ids_by_sample": by_sample,
        "graph_ids_in_neither": len(sources - sampled - remaining),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
