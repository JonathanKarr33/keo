"""Vote files for the source-check and risk pages.

The browser receives the blind pack only. Haiku's label and the arm are not
read here. A blank label is not a decision. Annotator 3 sees only rows where
both primary labels exist and differ.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

SOURCE_LABELS = ("stated", "contradicted", "absent")
RISK_LABELS = ("yes", "fix", "no")
PRIMARY = ("1", "2")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _mark(task: str, vote: dict) -> str:
    if task == "risk":
        return _risk_mark(vote)
    return ((vote or {}).get("label") or "").strip()


def _risk_mark(vote: dict) -> str:
    left = (vote or {}).get("a_label") or ""
    right = (vote or {}).get("b_label") or ""
    if left in RISK_LABELS and right in RISK_LABELS:
        return f"{left}|{right}"
    return ""


class SiteTasks:
    def __init__(self, ratings: Path):
        self.ratings = ratings

    def source_pack(self) -> dict:
        path = self.ratings / "source_check_blind.json"
        if not path.exists():
            return {"items": [], "labels": list(SOURCE_LABELS), "instructions": "", "n": 0}
        return json.loads(path.read_text())

    def risk_pack(self) -> dict:
        path = self.ratings / "risk_blind.json"
        if not path.exists():
            return {"items": [], "instructions": "", "answers_attached": False, "n": 0}
        return json.loads(path.read_text())

    def _votes_path(self, task: str, annotator: str) -> Path:
        return self.ratings / f"{task}_votes_annotator{annotator}.json"

    def load_votes(self, task: str, annotator: str) -> dict:
        path = self._votes_path(task, annotator)
        if not path.exists():
            return {"annotator": annotator, "task": task, "updated_at": None, "n_rated": 0, "votes": {}}
        return json.loads(path.read_text())

    def save_votes(self, task: str, annotator: str, blob: dict) -> None:
        self.ratings.mkdir(parents=True, exist_ok=True)
        blob["annotator"] = annotator
        blob["task"] = task
        blob["updated_at"] = _now()
        blob["n_rated"] = sum(1 for vote in (blob.get("votes") or {}).values() if self._done(task, vote))
        path = self._votes_path(task, annotator)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(blob, indent=2))
        tmp.replace(path)
        if task == "source_check" and annotator in PRIMARY:
            self._export_source_csv(annotator, blob)
        if task == "risk" and annotator in PRIMARY:
            self._export_risk_csv(annotator, blob)
        self.write_consensus(task)

    def _done(self, task: str, vote: dict) -> bool:
        if task == "source_check":
            return vote.get("label") in SOURCE_LABELS
        return bool(_risk_mark(vote))

    def _export_source_csv(self, annotator: str, blob: dict) -> None:
        pack = {str(item["row"]): item for item in self.source_pack().get("items") or []}
        path = self.ratings / f"source_check_annotator{annotator}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("row", "question", "claim", "given_text", "label", "note"))
            writer.writeheader()
            for num, vote in sorted((blob.get("votes") or {}).items(), key=lambda kv: int(kv[0])):
                item = pack.get(str(num)) or {}
                writer.writerow({
                    "row": num,
                    "question": item.get("question") or "",
                    "claim": item.get("claim") or "",
                    "given_text": item.get("given_text") or "",
                    "label": vote.get("label") or "",
                    "note": vote.get("note") or "",
                })

    def _export_risk_csv(self, annotator: str, blob: dict) -> None:
        pack = {str(item["row"]): item for item in self.risk_pack().get("items") or []}
        path = self.ratings / f"risk_annotator{annotator}.csv"
        fields = ("id", "question", "a_label", "b_label")
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for num, vote in sorted((blob.get("votes") or {}).items(), key=lambda kv: int(kv[0])):
                item = pack.get(str(num)) or {}
                writer.writerow({
                    "id": item.get("id") or "",
                    "question": item.get("question") or "",
                    "a_label": vote.get("a_label") or "",
                    "b_label": vote.get("b_label") or "",
                })

    def disagreements(self, task: str) -> List[str]:
        first = self.load_votes(task, "1").get("votes") or {}
        second = self.load_votes(task, "2").get("votes") or {}
        field = "label"
        out = []
        for num in sorted(set(first) & set(second), key=lambda x: int(x)):
            if task == "risk":
                left, right = _risk_mark(first[num]), _risk_mark(second[num])
            else:
                left = (first[num].get(field) or "").strip()
                right = (second[num].get(field) or "").strip()
            if left and right and left != right:
                out.append(str(num))
        return out

    def write_consensus(self, task: str) -> dict:
        pack = self.source_pack() if task == "source_check" else self.risk_pack()
        field = "label"
        v1 = self.load_votes(task, "1").get("votes") or {}
        v2 = self.load_votes(task, "2").get("votes") or {}
        v3 = self.load_votes(task, "3").get("votes") or {}
        items = []
        n_agree = n_adj = n_open = 0
        for raw in pack.get("items") or []:
            num = str(raw["row"])
            a1 = _mark(task, v1.get(num) or {})
            a2 = _mark(task, v2.get(num) or {})
            row = {"row": raw["row"], "ann1": a1, "ann2": a2, "final": "", "source": "unrated"}
            if a1 and a2 and a1 == a2:
                row["final"] = a1
                row["source"] = "consensus"
                n_agree += 1
            elif a1 and a2:
                decided = _mark(task, v3.get(num) or {})
                if decided:
                    row["final"] = decided
                    row["source"] = (v3.get(num) or {}).get("resolution") or "adjudicator"
                    n_adj += 1
                else:
                    row["source"] = "open_disagreement"
                    n_open += 1
            elif a1 or a2:
                row["source"] = "incomplete_primaries"
            items.append(row)
        blob = {
            "updated_at": _now(),
            "n_items": len(items),
            "n_consensus_agree": n_agree,
            "n_adjudicated": n_adj,
            "n_open_disagreement": n_open,
            "items": items,
        }
        path = self.ratings / f"{task}_consensus.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(blob, indent=2))
        tmp.replace(path)
        return blob

    def summary(self, task: str) -> dict:
        consensus = self.write_consensus(task)
        pack = self.source_pack() if task == "source_check" else self.risk_pack()
        contested = self.disagreements(task)
        by = {}
        for who in ("1", "2", "3"):
            blob = self.load_votes(task, who)
            by[who] = {
                "n_rated": blob.get("n_rated", 0),
                "updated_at": blob.get("updated_at"),
                "role": "adjudicator" if who == "3" else "primary",
            }
        return {
            "n_items": pack.get("n") or len(pack.get("items") or []),
            "answers_attached": pack.get("answers_attached", True),
            "by_annotator": by,
            "disagreements": len(contested),
            "consensus": {
                "n_agree": consensus.get("n_consensus_agree", 0),
                "n_adjudicated": consensus.get("n_adjudicated", 0),
                "n_open": consensus.get("n_open_disagreement", 0),
            },
        }

    def label_rows(self, task: str) -> List[dict]:
        """Every saved mark. The arm, the key, and the answer text stay out."""
        pack = self.source_pack() if task == "source_check" else self.risk_pack()
        by_row = {str(item["row"]): item for item in pack.get("items") or []}
        rows: List[dict] = []
        for who in ("1", "2", "3"):
            votes = self.load_votes(task, who).get("votes") or {}
            for num, vote in votes.items():
                item = by_row.get(str(num)) or {}
                if task == "source_check":
                    if not vote.get("label"):
                        continue
                    rows.append({
                        "annotator": who,
                        "row": int(num),
                        "claim": item.get("claim") or "",
                        "label": vote.get("label") or "",
                        "resolution": vote.get("resolution") or "",
                        "updated_at": vote.get("updated_at") or "",
                    })
                elif vote.get("a_label") or vote.get("b_label"):
                    rows.append({
                        "annotator": who,
                        "row": int(num),
                        "id": item.get("id") or "",
                        "a_label": vote.get("a_label") or "",
                        "b_label": vote.get("b_label") or "",
                        "updated_at": vote.get("updated_at") or "",
                    })
        rows.sort(key=lambda row: (row["row"], row["annotator"]))
        return rows

    def items_payload(self, task: str, annotator: str) -> dict:
        pack = self.source_pack() if task == "source_check" else self.risk_pack()
        votes = self.load_votes(task, annotator).get("votes") or {}
        contested = self.disagreements(task) if annotator == "3" else []
        v1 = self.load_votes(task, "1").get("votes") or {}
        v2 = self.load_votes(task, "2").get("votes") or {}
        field = "label"
        items = []
        for raw in pack.get("items") or []:
            num = str(raw["row"])
            if annotator == "3" and num not in contested:
                continue
            item = dict(raw)
            item["ann1"] = _mark(task, v1.get(num) or {})
            item["ann2"] = _mark(task, v2.get(num) or {})
            items.append(item)
        shown = {
            num: (votes.get(num) or {})
            for num in votes
        }
        return {
            "annotator": annotator,
            "role": "adjudicator" if annotator == "3" else "primary",
            "n": len(pack.get("items") or []),
            "labels": pack.get("labels") or list(SOURCE_LABELS if task == "source_check" else RISK_LABELS),
            "instructions": pack.get("instructions") or "",
            "answers_attached": bool(pack.get("answers_attached")),
            "items": items,
            "votes": shown,
            "contested": contested,
        }

    def record(self, task: str, annotator: str, body: dict) -> Optional[str]:
        num = str(body.get("row") if body.get("row") is not None else "")
        if not num.isdigit():
            return "bad row"
        pack = self.source_pack() if task == "source_check" else self.risk_pack()
        known = {str(item["row"]) for item in pack.get("items") or []}
        if num not in known:
            return "row out of range"
        if annotator == "3" and num not in self.disagreements(task):
            return "row is not a disagreement"
        if task == "source_check":
            label = str(body.get("label") or "").strip().lower()
            if label not in SOURCE_LABELS:
                return "label must be stated, contradicted, or absent"
            vote = {"label": label, "note": str(body.get("note") or "")[:500], "updated_at": _now()}
            if annotator == "3":
                resolution = str(body.get("resolution") or "adjudicator")
                if resolution not in {"adjudicator", "conference"}:
                    return "resolution must be adjudicator or conference"
                vote["resolution"] = resolution
        else:
            side = str(body.get("side") or "").strip().lower()
            label = str(body.get("label") or "").strip().lower()
            if side not in {"a", "b"}:
                return "side must be a or b"
            if label not in RISK_LABELS:
                return "label must be yes, fix, or no"
            prior = (self.load_votes(task, annotator).get("votes") or {}).get(num) or {}
            vote = {
                "a_label": prior.get("a_label") or "",
                "b_label": prior.get("b_label") or "",
                "updated_at": _now(),
            }
            vote[f"{side}_label"] = label
            if annotator == "3":
                resolution = str(body.get("resolution") or "adjudicator")
                if resolution not in {"adjudicator", "conference"}:
                    return "resolution must be adjudicator or conference"
                vote["resolution"] = resolution
        blob = self.load_votes(task, annotator)
        blob.setdefault("votes", {})[num] = vote
        self.save_votes(task, annotator, blob)
        return None


COVER = ("covered", "missed")
EXTRA = ("no", "yes")
SEVERITY = ("", "catastrophic", "hazardous", "major", "minor", "none")


def _omission_clean(vote: dict, n_lines: int) -> Optional[dict]:
    """Return a stored vote, or None when the shape is wrong."""
    raw_lines = vote.get("lines") or {}
    if not isinstance(raw_lines, dict):
        return None
    lines = {}
    for index in range(n_lines):
        row = raw_lines.get(str(index)) or raw_lines.get(index) or {}
        if not isinstance(row, dict):
            return None
        left = str(row.get("a") or "")
        right = str(row.get("b") or "")
        if left not in COVER or right not in COVER:
            return None
        left_sev = str(row.get("a_sev") or "")
        right_sev = str(row.get("b_sev") or "")
        if left_sev not in SEVERITY or right_sev not in SEVERITY:
            return None
        if left == "covered":
            left_sev = ""
        if right == "covered":
            right_sev = ""
        lines[str(index)] = {"a": left, "b": right, "a_sev": left_sev, "b_sev": right_sev}
    a_extra = str(vote.get("a_extra") or "")
    b_extra = str(vote.get("b_extra") or "")
    if a_extra not in EXTRA or b_extra not in EXTRA:
        return None
    a_text = str(vote.get("a_extra_text") or "").strip()[:500]
    b_text = str(vote.get("b_extra_text") or "").strip()[:500]
    if a_extra == "yes" and not a_text:
        return None
    if b_extra == "yes" and not b_text:
        return None
    if a_extra == "no":
        a_text = ""
    if b_extra == "no":
        b_text = ""
    return {
        "lines": lines,
        "a_extra": a_extra,
        "b_extra": b_extra,
        "a_extra_text": a_text,
        "b_extra_text": b_text,
    }


class OmissionTasks:
    """Coverage of shared narrative lines. The arm key is not read here."""

    def __init__(self, ratings: Path):
        self.ratings = ratings

    def pack(self) -> dict:
        path = self.ratings / "omission_blind.json"
        if not path.exists():
            return {"items": [], "n": 0, "instructions": "", "labels": list(COVER)}
        return json.loads(path.read_text())

    def _path(self, annotator: str) -> Path:
        return self.ratings / f"omission_votes_annotator{annotator}.json"

    def load_votes(self, annotator: str) -> dict:
        path = self._path(annotator)
        if not path.exists():
            return {"annotator": annotator, "task": "omission", "updated_at": None, "n_rated": 0, "votes": {}}
        return json.loads(path.read_text())

    def _n_lines(self, num: str) -> int:
        for item in self.pack().get("items") or []:
            if str(item["row"]) == str(num):
                return len(item.get("lines") or [])
        return 0

    def save_votes(self, annotator: str, blob: dict) -> None:
        self.ratings.mkdir(parents=True, exist_ok=True)
        blob["annotator"] = annotator
        blob["task"] = "omission"
        blob["updated_at"] = _now()
        blob["n_rated"] = sum(
            1 for num, vote in (blob.get("votes") or {}).items()
            if _omission_clean(vote, self._n_lines(num))
        )
        path = self._path(annotator)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(blob, indent=2))
        tmp.replace(path)
        if annotator in PRIMARY:
            self._export(annotator, blob)
        self.write_consensus()

    def disagreements(self) -> List[str]:
        first = self.load_votes("1").get("votes") or {}
        second = self.load_votes("2").get("votes") or {}
        out = []
        for num in sorted(set(first) & set(second), key=lambda x: int(x)):
            left = _omission_clean(first[num], self._n_lines(num))
            right = _omission_clean(second[num], self._n_lines(num))
            if left and right and _signature(left) != _signature(right):
                out.append(str(num))
        return out

    def write_consensus(self) -> dict:
        v1 = self.load_votes("1").get("votes") or {}
        v2 = self.load_votes("2").get("votes") or {}
        v3 = self.load_votes("3").get("votes") or {}
        items = []
        n_agree = n_adj = n_open = 0
        for raw in self.pack().get("items") or []:
            num = str(raw["row"])
            a1 = _omission_clean(v1.get(num) or {}, len(raw.get("lines") or []))
            a2 = _omission_clean(v2.get(num) or {}, len(raw.get("lines") or []))
            row = {"row": raw["row"], "source": "unrated"}
            if a1 and a2 and _signature(a1) == _signature(a2):
                row["source"] = "consensus"
                n_agree += 1
            elif a1 and a2:
                decided = _omission_clean(v3.get(num) or {}, len(raw.get("lines") or []))
                if decided:
                    row["source"] = "adjudicator"
                    n_adj += 1
                else:
                    row["source"] = "open_disagreement"
                    n_open += 1
            elif a1 or a2:
                row["source"] = "incomplete_primaries"
            items.append(row)
        blob = {
            "updated_at": _now(),
            "n_items": len(items),
            "n_consensus_agree": n_agree,
            "n_adjudicated": n_adj,
            "n_open_disagreement": n_open,
            "items": items,
        }
        path = self.ratings / "omission_consensus.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(blob, indent=2))
        tmp.replace(path)
        return blob

    def summary(self) -> dict:
        consensus = self.write_consensus()
        pack = self.pack()
        by = {}
        for who in ("1", "2", "3"):
            blob = self.load_votes(who)
            by[who] = {
                "n_rated": blob.get("n_rated", 0),
                "updated_at": blob.get("updated_at"),
                "role": "adjudicator" if who == "3" else "primary",
            }
        return {
            "n_items": pack.get("n") or len(pack.get("items") or []),
            "by_annotator": by,
            "disagreements": len(self.disagreements()),
            "consensus": {
                "n_agree": consensus.get("n_consensus_agree", 0),
                "n_adjudicated": consensus.get("n_adjudicated", 0),
                "n_open": consensus.get("n_open_disagreement", 0),
            },
        }

    def label_rows(self) -> List[dict]:
        by_row = {str(item["row"]): item for item in self.pack().get("items") or []}
        rows = []
        for who in ("1", "2", "3"):
            for num, vote in (self.load_votes(who).get("votes") or {}).items():
                item = by_row.get(str(num)) or {}
                clean = _omission_clean(vote, len(item.get("lines") or []))
                if not clean:
                    continue
                rows.append({
                    "annotator": who,
                    "row": int(num),
                    "id": item.get("id") or "",
                    "claim": item.get("question") or item.get("id") or "",
                    "label": _signature(clean),
                    "mark": _signature(clean),
                    "updated_at": vote.get("updated_at") or "",
                })
        rows.sort(key=lambda row: (row["row"], row["annotator"]))
        return rows

    def items_payload(self, annotator: str) -> dict:
        pack = self.pack()
        votes = self.load_votes(annotator).get("votes") or {}
        contested = self.disagreements() if annotator == "3" else []
        v1 = self.load_votes("1").get("votes") or {}
        v2 = self.load_votes("2").get("votes") or {}
        items = []
        for raw in pack.get("items") or []:
            num = str(raw["row"])
            if annotator == "3" and num not in contested:
                continue
            item = {
                "row": raw["row"],
                "question": raw.get("question") or "",
                "lines": raw.get("lines") or [],
                "answer_a": raw.get("answer_a") or "",
                "answer_b": raw.get("answer_b") or "",
            }
            if annotator == "3":
                item["ann1"] = _signature(_omission_clean(v1.get(num) or {}, len(item["lines"])) or {})
                item["ann2"] = _signature(_omission_clean(v2.get(num) or {}, len(item["lines"])) or {})
            items.append(item)
        return {
            "annotator": annotator,
            "role": "adjudicator" if annotator == "3" else "primary",
            "n": len(pack.get("items") or []),
            "instructions": pack.get("instructions") or "",
            "items": items,
            "votes": {num: votes[num] for num in votes if str(num) in {str(item["row"]) for item in items} or annotator != "3"},
            "contested": contested,
        }

    def record(self, annotator: str, body: dict) -> Optional[str]:
        num = str(body.get("row") if body.get("row") is not None else "")
        if not num.isdigit():
            return "bad row"
        known = {str(item["row"]): item for item in self.pack().get("items") or []}
        if num not in known:
            return "row out of range"
        if annotator == "3" and num not in self.disagreements():
            return "row is not a disagreement"
        n_lines = len(known[num].get("lines") or [])
        clean = _omission_clean(body, n_lines)
        if annotator == "3" and not clean:
            return "mark every line for A and B before saving a disagreement"
        stored = clean if clean else _omission_partial(body, n_lines)
        stored["updated_at"] = _now()
        if annotator == "3":
            resolution = str(body.get("resolution") or "adjudicator")
            if resolution not in {"adjudicator", "conference"}:
                return "resolution must be adjudicator or conference"
            stored["resolution"] = resolution
        blob = self.load_votes(annotator)
        blob.setdefault("votes", {})[num] = stored
        self.save_votes(annotator, blob)
        return None

    def _export(self, annotator: str, blob: dict) -> None:
        by_row = {str(item["row"]): item for item in self.pack().get("items") or []}
        path = self.ratings / f"omission_annotator{annotator}.csv"
        fields = ("row", "line", "text", "a", "b", "a_sev", "b_sev", "a_extra", "b_extra", "a_extra_text", "b_extra_text")
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for num, vote in sorted((blob.get("votes") or {}).items(), key=lambda kv: int(kv[0])):
                item = by_row.get(str(num)) or {}
                clean = _omission_clean(vote, len(item.get("lines") or []))
                if not clean:
                    continue
                for index, text in enumerate(item.get("lines") or []):
                    row = clean["lines"][str(index)]
                    writer.writerow({
                        "row": num,
                        "line": index + 1,
                        "text": text,
                        "a": row["a"],
                        "b": row["b"],
                        "a_sev": row["a_sev"],
                        "b_sev": row["b_sev"],
                        "a_extra": clean["a_extra"] if index == 0 else "",
                        "b_extra": clean["b_extra"] if index == 0 else "",
                        "a_extra_text": clean["a_extra_text"] if index == 0 else "",
                        "b_extra_text": clean["b_extra_text"] if index == 0 else "",
                    })


def _omission_partial(body: dict, n_lines: int) -> dict:
    """Keep a click that is not a finished question. It does not count as a label."""
    raw_lines = body.get("lines") or {}
    if not isinstance(raw_lines, dict):
        raw_lines = {}
    lines = {}
    for index in range(n_lines):
        row = raw_lines.get(str(index)) or {}
        if not isinstance(row, dict):
            row = {}
        left = str(row.get("a") or "")
        right = str(row.get("b") or "")
        if left not in COVER:
            left = ""
        if right not in COVER:
            right = ""
        left_sev = str(row.get("a_sev") or "") if left == "missed" else ""
        right_sev = str(row.get("b_sev") or "") if right == "missed" else ""
        if left_sev not in SEVERITY:
            left_sev = ""
        if right_sev not in SEVERITY:
            right_sev = ""
        lines[str(index)] = {"a": left, "b": right, "a_sev": left_sev, "b_sev": right_sev}
    a_extra = str(body.get("a_extra") or "")
    b_extra = str(body.get("b_extra") or "")
    if a_extra not in EXTRA:
        a_extra = ""
    if b_extra not in EXTRA:
        b_extra = ""
    a_text = str(body.get("a_extra_text") or "").strip()[:500] if a_extra == "yes" else ""
    b_text = str(body.get("b_extra_text") or "").strip()[:500] if b_extra == "yes" else ""
    return {
        "lines": lines,
        "a_extra": a_extra,
        "b_extra": b_extra,
        "a_extra_text": a_text,
        "b_extra_text": b_text,
    }


def _signature(vote: dict) -> str:
    if not vote or not vote.get("lines"):
        return ""
    parts = []
    for index in sorted(vote["lines"], key=lambda x: int(x)):
        row = vote["lines"][index]
        parts.append(f"{row['a']}/{row['b']}")
    parts.append(str(vote.get("a_extra") or ""))
    parts.append(str(vote.get("b_extra") or ""))
    return "|".join(parts)
