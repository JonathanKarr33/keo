#!/usr/bin/env python3
"""Blind omission pack. Same narrative lines for both raters.

The lines are sentences from the 100 narratives the control graph was built
from. A question keeps a narrative when that narrative contains an entity
named in either answer's retrieved triples. Lines that also contain a
severity-lexicon term come first. The arm assignment stays in the key.

    python build_omission_pack.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
QA = HERE.parent
import sys
sys.path.insert(0, str(QA))

from severity_lexicon import SEVERITY_TERMS  # noqa: E402

PHI4 = QA / "evaluation_results" / "ablations" / "phi4"
NARRATIVES = (
    QA.parent
    / "kg/output/kg_llm/gpt4o_with_nodes_batches/100/gpt4o_withprevnodes_100.csv"
)
SOURCE_KEY = QA / "revision_runs" / "expert_labeled" / "expert_source_check_key.json"
RISK_KEY = QA / "revision_runs" / "expert_labeled" / "expert_risk_sheet_key.json"
KEY_OUT = QA / "revision_runs" / "expert_labeled" / "expert_omission_key.json"
PACK_OUT = HERE / "ratings" / "omission_blind.json"
N_QUESTIONS = 20
MAX_LINES = 4
SEED = 13


def _answers(path: Path, field: str) -> dict:
    out = {}
    for row in json.loads(path.read_text()):
        body = row.get(field) or {}
        if not isinstance(body, dict):
            continue
        text = (body.get("answer") or "").strip()
        triples = ((body.get("evidence") or {}).get("triples") or [])
        if text:
            out[str(row.get("question_id"))] = {"answer": text, "triples": triples, "question": row.get("question") or ""}
    return out


def _entities(triples) -> list:
    names = []
    seen = set()
    for triple in triples or []:
        for side in ("head", "tail"):
            name = str((triple or {}).get(side) or "").strip()
            key = name.lower()
            if len(name) >= 4 and key not in seen:
                seen.add(key)
                names.append(name)
    return names


def _line(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip(" ,")
    if len(cleaned) <= 320:
        return cleaned
    cut = cleaned[:320]
    stop = max(cut.rfind(". "), cut.rfind("; "))
    if stop >= 80:
        return cut[: stop + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "…"


def _has_term(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in SEVERITY_TERMS)


def _lines_for(names: list, narratives: list) -> list:
    """Narratives that name a specific retrieved entity.

    A name that shows up in many records (STRUCK, AFTER TAKEOFF) does not
    pick a question. Names in five records or fewer do.
    """
    freq = []
    for name in names:
        lowered_name = name.lower()
        count = sum(lowered_name in text.lower() for text in narratives)
        if 0 < count <= 5:
            freq.append(name)
    if len(freq) < 2:
        freq = [
            name for name in names
            if 0 < sum(name.lower() in text.lower() for text in narratives) <= 12
        ]
    scored = []
    for index, text in enumerate(narratives):
        lowered = text.lower()
        hits = [name for name in freq if name.lower() in lowered]
        if hits:
            scored.append((len(hits), index, text))
    scored.sort(key=lambda row: (-row[0], row[1]))
    lexicon = [row for row in scored if _has_term(row[2])]
    chosen = lexicon[:MAX_LINES]
    if len(chosen) < 2:
        used = {row[1] for row in chosen}
        for row in scored:
            if row[1] not in used:
                chosen.append(row)
            if len(chosen) >= MAX_LINES:
                break
    lines = []
    for hits, index, text in chosen[:MAX_LINES]:
        line = _line(text)
        if len(line) < 40:
            continue
        lines.append({
            "text": line,
            "record_index": index,
            "entity_hits": hits,
            "lexicon_term": _has_term(text),
        })
    return lines


def build() -> dict:
    if not NARRATIVES.exists():
        raise SystemExit(f"missing narratives: {NARRATIVES}")
    frame = pd.read_csv(NARRATIVES)
    narratives = frame["c119"].fillna("").astype(str).tolist()
    mst = _answers(PHI4 / "mst_on_freq" / "answers.json", "keo_answer")
    risk = _answers(PHI4 / "risk_floor0.25" / "answers.json", "risk_answer")
    key_rows = {str(row["id"]): row for row in json.loads(RISK_KEY.read_text())["rows"]}
    source_ids = []
    if SOURCE_KEY.exists():
        seen = []
        for row in json.loads(SOURCE_KEY.read_text()).get("rows") or []:
            qid = row.get("question_id") or ""
            if qid and qid not in seen:
                seen.append(qid)
        source_ids = seen
    pool = [qid for qid in source_ids if qid in key_rows and qid in mst and qid in risk]
    rest = sorted(set(key_rows) & set(mst) & set(risk) - set(pool))
    rng = random.Random(SEED)
    rng.shuffle(rest)
    order = pool + rest

    items = []
    audit = []
    for qid in order:
        side = key_rows[qid]
        names = _entities(mst[qid]["triples"]) + _entities(risk[qid]["triples"])
        # Keep first occurrence. The union is the shared reference, not one arm.
        unique = []
        seen_names = set()
        for name in names:
            if name.lower() not in seen_names:
                seen_names.add(name.lower())
                unique.append(name)
        lines = _lines_for(unique, narratives)
        if len(lines) < 2:
            continue
        texts = {"mst": mst[qid]["answer"], "risk": risk[qid]["answer"]}
        row_n = len(items) + 1
        items.append({
            "row": row_n,
            "id": qid,
            "question": mst[qid]["question"],
            "lines": [line["text"] for line in lines],
            "answer_a": texts[side["a"]],
            "answer_b": texts[side["b"]],
        })
        audit.append({
            "row": row_n,
            "id": qid,
            "a": side["a"],
            "b": side["b"],
            "lines": lines,
        })
        if len(items) >= N_QUESTIONS:
            break
    if len(items) < N_QUESTIONS:
        raise SystemExit(f"only {len(items)} questions had two narrative lines")
    pack = {
        "task": "omission",
        "seed": SEED,
        "n": len(items),
        "labels": ["covered", "missed"],
        "instructions": (
            "These lines are from the narratives. "
            "Mark whether answer A says the line, and whether answer B says it. "
            "Use only the answers on this page. "
            "A warning the lines do not contain is written in the box. "
            "Leave a line blank if you have not decided."
        ),
        "items": items,
    }
    leaked = []
    for item in items:
        blob = json.dumps(item).lower()
        if "mst" in blob or "risk_floor" in blob or "lexicon" in blob:
            leaked.append(item["id"])
    if leaked:
        raise SystemExit(f"blind pack names an arm: {leaked[:5]}")
    return {"pack": pack, "audit": {"seed": SEED, "n": len(audit), "rows": audit}}


def main() -> None:
    built = build()
    PACK_OUT.parent.mkdir(parents=True, exist_ok=True)
    PACK_OUT.write_text(json.dumps(built["pack"], indent=1) + "\n")
    KEY_OUT.write_text(json.dumps(built["audit"], indent=1) + "\n")
    lengths = [len(item["lines"]) for item in built["pack"]["items"]]
    print(json.dumps({
        "n": built["pack"]["n"],
        "lines_min": min(lengths),
        "lines_max": max(lengths),
        "pack": str(PACK_OUT),
        "key": str(KEY_OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
