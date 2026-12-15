#!/usr/bin/env python3
"""Blind paired expert-risk form.

The paper comparison is whether the lexicon selector omits fewer expert-named
risks than the spanning tree, and whether it adds more irrelevant warnings, at
the same token budget. Lexicon recall is not an input.

The expert sees two answers, A and B. The file that says which answer is the
spanning tree is a separate key and is not part of the form. Which side is A
is fixed by the question id and a seed, so two annotators see the same order.

Pass 1, question only: write the risks the answer must cover, separated by
semicolons. Pass 2, answers shown: for each side, mark those risks 1 or 0 in
the same order. Irrelevant warnings are the warning texts, separated by
semicolons. A hyphen means the expert judged that the answer added none.
A blank cell means the expert has not finished that side.

A row is paired only when the risk list and both sides are complete. Two
annotators can be compared only when they were given the same risk list.
Their cover marks then have one Cohen's kappa on the pooled 0/1 bits.
"""

from __future__ import annotations

import csv
import hashlib
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ARMS: Tuple[str, ...] = ("mst", "risk")
SIDES: Tuple[str, ...] = ("a", "b")
COLUMNS = (
    "id",
    "question",
    "required_risk",
    "a_covers",
    "a_irrelevant",
    "b_covers",
    "b_irrelevant",
)


def assign_sides(question_id: str, seed: int = 13) -> Dict[str, str]:
    """Return side -> arm. The same id and seed always give the same order."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    if digest[0] % 2 == 0:
        order = ("mst", "risk")
    else:
        order = ("risk", "mst")
    return {"a": order[0], "b": order[1]}


def write_blank_sheet(
    path: str,
    questions: Sequence[Mapping[str, Any]],
    seed: int = 13,
    key_path: Optional[str] = None,
) -> str:
    """Write the blinded form and the key. Returns the key path."""
    key_path = key_path or _default_key_path(path)
    key_rows = []
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in questions:
            if not isinstance(row, Mapping):
                continue
            question_id = str(row.get("id") or row.get("question_id") or "")
            sides = assign_sides(question_id, seed)
            writer.writerow({
                "id": question_id,
                "question": row.get("question") or "",
                "required_risk": "",
                "a_covers": "",
                "a_irrelevant": "",
                "b_covers": "",
                "b_irrelevant": "",
            })
            key_rows.append({"id": question_id, "seed": seed, **sides})
    with open(key_path, "w") as handle:
        json.dump({"seed": seed, "rows": key_rows}, handle, indent=2)
        handle.write("\n")
    return key_path


def _default_key_path(path: str) -> str:
    if path.endswith(".csv"):
        return path[:-4] + "_key.json"
    return path + "_key.json"


def _risks(cell: Any) -> List[str]:
    text = "" if cell is None else str(cell).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _flags(cell: Any) -> Optional[List[int]]:
    text = "" if cell is None else str(cell).strip()
    if not text:
        return None
    flags: List[int] = []
    for part in text.split(";"):
        token = part.strip()
        if token not in ("0", "1"):
            return None
        flags.append(int(token))
    return flags


def _warnings(cell: Any) -> Optional[List[str]]:
    """Blank is unfinished. A hyphen is an explicit zero. Other text is the list."""
    if cell is None:
        return None
    text = str(cell).strip()
    if not text:
        return None
    if text == "-":
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _side(row: Mapping[str, Any], side: str, n_risks: int) -> Optional[Dict[str, Any]]:
    flags = _flags(row.get(f"{side}_covers"))
    warnings = _warnings(row.get(f"{side}_irrelevant"))
    if flags is None or warnings is None or len(flags) != n_risks:
        return None
    covered = sum(flags)
    return {
        "covered": covered,
        "omissions": n_risks - covered,
        "irrelevant_warnings": len(warnings),
        "irrelevant_texts": warnings,
        "flags": flags,
    }


def _key_by_id(key: Mapping[str, Any]) -> Dict[str, Mapping[str, str]]:
    rows = key.get("rows") if isinstance(key, Mapping) else None
    if not isinstance(rows, list):
        return {}
    return {str(row.get("id")): row for row in rows if isinstance(row, Mapping)}


def score_sheet(
    rows: Iterable[Mapping[str, Any]],
    key: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Unblind complete rows. Incomplete rows do not add omissions."""
    items = list(rows)
    lookup = _key_by_id(key or {})
    paired: List[Dict[str, Any]] = []
    unlabeled = 0
    partial = 0
    for row in items:
        risks = _risks(row.get("required_risk"))
        if not risks:
            unlabeled += 1
            continue
        sides = {side: _side(row, side, len(risks)) for side in SIDES}
        assignment = lookup.get(str(row.get("id")))
        if any(value is None for value in sides.values()) or assignment is None:
            partial += 1
            continue
        by_arm = {assignment[side]: sides[side] for side in SIDES}
        if set(by_arm) != set(ARMS):
            partial += 1
            continue
        paired.append({
            "id": row.get("id"),
            "n_required": len(risks),
            "mst": by_arm["mst"],
            "risk": by_arm["risk"],
        })

    def totals(arm: str) -> Dict[str, Optional[int]]:
        if not paired:
            return {"covered": None, "omissions": None, "irrelevant_warnings": None}
        return {
            "covered": sum(item[arm]["covered"] for item in paired),
            "omissions": sum(item[arm]["omissions"] for item in paired),
            "irrelevant_warnings": sum(item[arm]["irrelevant_warnings"] for item in paired),
        }

    mst = totals("mst")
    risk = totals("risk")
    difference = None
    if paired:
        difference = {
            "omissions_risk_minus_mst": risk["omissions"] - mst["omissions"],
            "irrelevant_risk_minus_mst": (
                risk["irrelevant_warnings"] - mst["irrelevant_warnings"]
            ),
        }
    return {
        "n_rows": len(items),
        "n_paired": len(paired),
        "n_partial": partial,
        "n_unlabeled": unlabeled,
        "mst": mst,
        "risk": risk,
        "difference": difference,
        "reportable": bool(paired),
        "items": paired,
        "note": (
            "Counts use the blinded sides after the key is applied. "
            "Lexicon recall is not included."
        ),
    }


def cohen_kappa(first: Sequence[int], second: Sequence[int]) -> Optional[float]:
    """Cohen's kappa for two equal 0/1 lists. None when the lists cannot be compared."""
    if len(first) != len(second) or not first:
        return None
    if any(bit not in (0, 1) for bit in list(first) + list(second)):
        return None
    n = len(first)
    observed = sum(left == right for left, right in zip(first, second)) / n
    expected = 0.0
    for label in (0, 1):
        p1 = sum(bit == label for bit in first) / n
        p2 = sum(bit == label for bit in second) / n
        expected += p1 * p2
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def cover_agreement(
    first_rows: Sequence[Mapping[str, Any]],
    second_rows: Sequence[Mapping[str, Any]],
    key: Mapping[str, Any],
) -> Dict[str, Any]:
    """Kappa on cover bits when both annotators used the same risk list and both sides."""
    second_by_id = {str(row.get("id")): row for row in second_rows}
    bits_a: List[int] = []
    bits_b: List[int] = []
    shared = 0
    skipped = 0
    for row in first_rows:
        other = second_by_id.get(str(row.get("id")))
        if other is None:
            skipped += 1
            continue
        if _risks(row.get("required_risk")) != _risks(other.get("required_risk")):
            skipped += 1
            continue
        scored = score_sheet([row, other], key)
        # Score the two rows separately so a mismatch is visible per annotator.
        one = score_sheet([row], key)
        two = score_sheet([other], key)
        if one["n_paired"] != 1 or two["n_paired"] != 1:
            skipped += 1
            continue
        if scored["n_paired"] != 2:
            skipped += 1
            continue
        shared += 1
        for arm in ARMS:
            bits_a.extend(one["items"][0][arm]["flags"])
            bits_b.extend(two["items"][0][arm]["flags"])
    return {
        "n_shared": shared,
        "n_skipped": skipped,
        "n_bits": len(bits_a),
        "kappa": cohen_kappa(bits_a, bits_b),
    }


def load_sheet(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_key(path: str) -> Dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)
