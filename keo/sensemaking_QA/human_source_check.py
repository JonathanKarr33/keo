#!/usr/bin/env python3
"""Human source check: does the given text state this claim?

Build: sample factual claims that Haiku extracted from the E4B graph and
length-matched chunk answers. Each row shows one claim and the full text its
answerer was given (graph: triples, component summaries, and records; chunks:
the recovered window). The expert marks the claim stated, contradicted, or
absent. Haiku's label and the arm are kept in a separate key. The card format
can still hint at the arm, because a graph card lists triples.

Score: support rate per arm from the expert labels, agreement with Haiku on the
same claims, and Cohen's kappa between two experts. A blank label is not
counted. Nothing is filled in from Haiku. Haiku's graph labels come from the
full card once that rescore is done; until then the key says triples_only and
Haiku agreement on graph rows compares different texts. Rebuild after the rescore.

  python human_source_check.py build
  python human_source_check.py score expert_source_check_a1.csv [expert_source_check_a2.csv]
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
RUNS = HERE / "revision_runs"
JUDGE = RUNS / "grounded_sourcecard" / "claude-haiku-4-5-20251001" / "e4b"
OUT_DIR = RUNS / "expert_labeled"
SHEET = OUT_DIR / "expert_source_check.csv"
KEY = OUT_DIR / "expert_source_check_key.json"
LABELS = ("stated", "contradicted", "absent")
HAIKU_TO_LABEL = {"supported": "stated", "contradicted": "contradicted", "not_in_source": "absent"}
COLUMNS = ("row", "question", "claim", "given_text", "label", "note")


def _graph_card(full: Mapping, triples: Sequence[Mapping]) -> str:
    lines = [f'{t["head"]} — {t.get("relation") or "related_to"} — {t["tail"]}' for t in triples]
    return "\n".join(["GRAPH FACTS:", *lines, "", full["community"], "", "RECORDS:", full["records"]])


def build(n_questions: int = 20, per_arm: int = 3, seed: int = 13) -> Dict[str, int]:
    if SHEET.exists() and any(_label(r.get("label")) for r in _read(SHEET)):
        raise SystemExit(f"{SHEET} already has labels; not overwriting")
    rng = random.Random(seed)
    graph_path = JUDGE / "keo_full_answer.json"
    haiku_card = "full"
    if not graph_path.exists() or json.loads(graph_path.read_text()).get("n_scored", 0) < 83:
        graph_path, haiku_card = JUDGE / "keo_answer.json", "triples_only"
    graph_items = {
        i["question_id"]: i for i in json.loads(graph_path.read_text())["items"] if i.get("claims")
    }
    chunk_items = {i["question_id"]: i for i in json.loads((JUDGE / "chunk_tok_answer.json").read_text())["items"]}
    full = {c["question_id"]: c for c in json.loads((RUNS / "full_graph_cards.json").read_text())["stacks"]["e4b"]["cards"]}
    chunks = {c["question_id"]: c["context"] for c in json.loads((RUNS / "chunk_cards.json").read_text())["stacks"]["e4b"]["cards"]}
    rows = json.loads((RUNS / "anchored_rejudge" / "e4b" / "answers.json").read_text())
    triples = {
        r["question_id"]: (r["keo_answer"].get("evidence") or {}).get("triples") or []
        for r in rows if isinstance(r.get("keo_answer"), dict)
    }
    qids = sorted(set(graph_items) & set(chunk_items) & set(full) & set(chunks))
    rng.shuffle(qids)
    chosen = qids[:n_questions]

    entries: List[Dict] = []
    for qid in chosen:
        for arm, item, card in (
            ("graph", graph_items[qid], _graph_card(full[qid], triples.get(qid, []))),
            ("chunks", chunk_items[qid], chunks[qid]),
        ):
            factual = [c for c in item.get("claims") or [] if c.get("label") in HAIKU_TO_LABEL]
            rng.shuffle(factual)
            for claim in factual[:per_arm]:
                entries.append({
                    "question_id": qid,
                    "question": item.get("question") or "",
                    "claim": claim["text"],
                    "given_text": card,
                    "arm": arm,
                    "haiku": HAIKU_TO_LABEL[claim["label"]],
                })
    rng.shuffle(entries)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SHEET, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for index, entry in enumerate(entries, 1):
            writer.writerow({
                "row": index,
                "question": entry["question"],
                "claim": entry["claim"],
                "given_text": entry["given_text"],
                "label": "",
                "note": "",
            })
    key = {
        "seed": seed,
        "haiku_graph_card": haiku_card,
        "labels": list(LABELS),
        "rows": [
            {"row": i, "question_id": e["question_id"], "arm": e["arm"], "haiku": e["haiku"]}
            for i, e in enumerate(entries, 1)
        ],
    }
    KEY.write_text(json.dumps(key, indent=2) + "\n")
    return {
        "haiku_graph_card": haiku_card,
        "rows": len(entries),
        "questions": len(chosen),
        "graph": sum(e["arm"] == "graph" for e in entries),
        "chunks": sum(e["arm"] == "chunks" for e in entries),
    }


def _label(cell: Optional[str]) -> Optional[str]:
    text = (cell or "").strip().lower()
    return text if text in LABELS else None


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> Optional[float]:
    if len(first) != len(second) or not first:
        return None
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    cats = set(first) | set(second)
    expected = sum((first.count(c) / n) * (second.count(c) / n) for c in cats)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def score(sheet_rows: Sequence[Mapping], key: Mapping, second: Optional[Sequence[Mapping]] = None) -> Dict:
    by_row = {int(r["row"]): r for r in key["rows"]}
    labeled = []
    for row in sheet_rows:
        label = _label(row.get("label"))
        meta = by_row.get(int(row["row"]))
        if label and meta:
            labeled.append({"row": int(row["row"]), "label": label, **meta})

    def rate(arm: str) -> Dict:
        rows = [r for r in labeled if r["arm"] == arm]
        stated = sum(r["label"] == "stated" for r in rows)
        return {"n": len(rows), "stated": stated, "support_rate": round(stated / len(rows), 3) if rows else None}

    agree = [r for r in labeled]
    result = {
        "n_rows": len(sheet_rows),
        "n_labeled": len(labeled),
        "graph": rate("graph"),
        "chunks": rate("chunks"),
        "haiku_agreement": round(sum(r["label"] == r["haiku"] for r in agree) / len(agree), 3) if agree else None,
        "haiku_kappa": cohen_kappa([r["label"] for r in agree], [r["haiku"] for r in agree]),
        "haiku_graph_card": key.get("haiku_graph_card"),
        "reportable": bool(labeled) and len(labeled) == len(sheet_rows),
    }
    if second is not None:
        other = {int(r["row"]): _label(r.get("label")) for r in second}
        pairs = [(r["label"], other.get(r["row"])) for r in labeled if other.get(r["row"])]
        result["expert_pairs"] = len(pairs)
        result["expert_kappa"] = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    return result


def _read(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        print(json.dumps(build(), indent=2))
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "score":
        key = json.loads(KEY.read_text())
        second = _read(Path(sys.argv[3])) if len(sys.argv) >= 4 else None
        print(json.dumps(score(_read(Path(sys.argv[2])), key, second), indent=2))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
