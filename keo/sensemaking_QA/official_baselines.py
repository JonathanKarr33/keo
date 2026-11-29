"""Shared pieces for the official LightRAG and GraphRAG runs.

The homemade chunk protocol stays in ``graphrag_bench_protocol``. This module
loads the same questions, keeps finished answers across a crash, and scores
them. The programs themselves are called from ``run_official_baselines``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from external_bench import rouge_l

Question = dict
Answer = dict


def read_json(path: str | Path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: object) -> None:
    """Replace ``path`` only after the new file is fully written."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    temporary.replace(destination)


def load_benchmark_rows(path: str) -> list[Question]:
    """Questions already answered by the homemade protocol, in that order."""
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} has no questions")
    out: list[Question] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{path} has a row that is not an object")
        qid = str(row.get("id") or "")
        question = str(row.get("question") or "").strip()
        gold = str(row.get("gold_answer") or row.get("answer") or "")
        if not qid or not question or not gold.strip():
            raise ValueError(f"{path} has a row without id, question, or gold answer")
        out.append({
            "id": qid,
            "question": question,
            "question_type": str(row.get("question_type") or ""),
            "gold_answer": gold,
        })
    return out


def load_successes(path: str) -> dict[str, Answer]:
    """Answers that finished. A row with an error, or an empty answer, is retried."""
    file = Path(path)
    if not file.exists():
        return {}
    rows = read_json(file)
    if not isinstance(rows, list):
        return {}
    kept: dict[str, Answer] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("error"):
            continue
        answer = str(row.get("generated_answer") or "").strip()
        qid = str(row.get("id") or "")
        if qid and answer:
            kept[qid] = row
    return kept


def write_rows(path: str, rows: Sequence[Mapping]) -> None:
    write_json(path, list(rows))


def score_successes(rows: Sequence[Mapping], gold_by_id: Mapping[str, str]) -> dict:
    """Mean ROUGE-L over answers that have text. Errors stay out of the mean."""
    values: list[float] = []
    errors = 0
    for row in rows:
        if row.get("error") or not str(row.get("generated_answer") or "").strip():
            errors += 1
            continue
        gold = gold_by_id.get(str(row.get("id")))
        if gold is None:
            continue
        values.append(rouge_l(str(row.get("generated_answer") or ""), gold))
    return {
        "n": len(values),
        "errors": errors,
        "rouge_l": (sum(values) / len(values)) if values else 0.0,
    }


def sampling_kwargs_for_luna(kwargs: Mapping) -> dict:
    """gpt-5.6-luna rejects temperature and the older max_tokens name."""
    cleaned = dict(kwargs)
    cleaned.pop("temperature", None)
    cleaned.pop("top_p", None)
    if "max_tokens" in cleaned and "max_completion_tokens" not in cleaned:
        cleaned["max_completion_tokens"] = cleaned.pop("max_tokens")
    else:
        cleaned.pop("max_tokens", None)
    return cleaned
