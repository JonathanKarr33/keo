#!/usr/bin/env python3
"""Drop a preference pair when either answer names the graph.

A pair is excluded when one answer contains "knowledge graph" or the word
"graph", including "graph-based". The match ignores case. Chunk answers in
the 40-pair pack do not contain those words; the graph answers do.

Prints the gold-standard labels that remain. Does not rewrite the rating files.

  python exclude_graph_named_pairs.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATINGS = HERE / "ratings"
PACK = RATINGS / "answer_calibration_n40.json"
KEY = RATINGS / "answer_calibration_n40_key.json"
CONSENSUS = RATINGS / "human_pref_consensus.json"

# "knowledge graph" is already covered by the word "graph". Both are listed
# so the rule matches the wording of the check.
GRAPH_NAME = re.compile(r"knowledge\s+graph|\bgraph\b", re.I)


def names_graph(text: str) -> bool:
    return bool(GRAPH_NAME.search(text or ""))


def main() -> None:
    pack = {row["item_id"]: row for row in json.loads(PACK.read_text())["items"]}
    key = {row["item_id"]: row for row in json.loads(KEY.read_text())["items"]}
    consensus = json.loads(CONSENSUS.read_text())["items"]

    kept = []
    dropped = []
    for row in consensus:
        item_id = row["item_id"]
        item = pack[item_id]
        left = item["answer_left"]
        right = item["answer_right"]
        if names_graph(left) or names_graph(right):
            side = "A" if names_graph(left) else "B"
            if names_graph(left) and names_graph(right):
                side = "A and B"
            dropped.append((row["item_num"], item_id, side, row["final_system"]))
        else:
            kept.append(row)

    print(f"pairs {len(consensus)}")
    print(f"excluded {len(dropped)}")
    print(f"kept {len(kept)}")
    print("kept final labels", dict(Counter(row["final_system"] for row in kept)))
    print("excluded pairs:")
    for item_num, item_id, side, final in dropped:
        system = key[item_id]["left_system"] if side == "A" else key[item_id]["right_system"]
        if side == "A and B":
            system = "both"
        print(f"  {item_num:2} {item_id}  named on {side} ({system})  final {final}")
    print("kept pairs:")
    for row in kept:
        print(f"  {row['item_num']:2} {row['item_id']}  final {row['final_system']}")


if __name__ == "__main__":
    main()
