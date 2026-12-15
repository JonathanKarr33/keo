#!/usr/bin/env python3
"""Length and highlight check for the 40-pair Phi-4 preference pack.

Word counts are whitespace tokens. The highlight check uses the same word
diff as the annotation page. An identifier-like token has a digit, a hyphen,
or is a short all-capital string. The page lowercases the chips it shows, so
the capital-letter rule is applied to the diff tokens before that lowercasing.
"""

from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACK = ROOT / "human_validation" / "ratings" / "answer_calibration_n40.json"
KEY = ROOT / "human_validation" / "ratings" / "answer_calibration_n40_key.json"
OUT = ROOT / "revision_runs" / "human_pack_length.json"
SITE = ROOT / "human_validation" / "pref_site"
sys.path.insert(0, str(SITE))

from serve import STOP, tokenize_words  # noqa: E402


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def is_id_like(token: str) -> bool:
    return bool(
        re.search(r"\d", token)
        or "-" in token
        or (token.isupper() and 2 <= len(token) <= 6 and token.isalpha())
    )


def is_word(token: str) -> bool:
    return bool(re.match(r"^[A-Za-z0-9]", token))


def highlighted_words(left: str, right: str) -> tuple:
    """Words the annotation page marks, before the 14-chip cap and lowercasing."""
    ta = tokenize_words(left)
    tb = tokenize_words(right)
    matcher = SequenceMatcher(None, [t.lower() for t in ta], [t.lower() for t in tb])
    only_left = []
    only_right = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            only_left.extend(t for t in ta[i1:i2] if is_word(t) and t.lower() not in STOP)
        if tag in ("replace", "insert"):
            only_right.extend(t for t in tb[j1:j2] if is_word(t) and t.lower() not in STOP)
    return only_left, only_right


def rate(tokens: list) -> dict:
    n = len(tokens)
    hits = sum(1 for token in tokens if is_id_like(token))
    return {"n": n, "id_like": hits, "rate": (hits / n) if n else 0.0}


def analyze() -> dict:
    pack = json.loads(PACK.read_text())
    key = {row["item_id"]: row for row in json.loads(KEY.read_text())["items"]}
    keo_words = []
    chunk_words = []
    base_tokens = []
    marked_tokens = []
    keo_marked = []
    chunk_marked = []
    for item in pack["items"]:
        sides = {
            key[item["item_id"]]["left_system"]: item.get("answer_left") or "",
            key[item["item_id"]]["right_system"]: item.get("answer_right") or "",
        }
        keo = sides["keo"]
        chunk = sides["chunk_tok"]
        keo_words.append(word_count(keo))
        chunk_words.append(word_count(chunk))
        only_keo, only_chunk = highlighted_words(keo, chunk)
        keo_marked.extend(only_keo)
        chunk_marked.extend(only_chunk)
        marked_tokens.extend(only_keo)
        marked_tokens.extend(only_chunk)
        base_tokens.extend(
            token
            for token in tokenize_words(keo + "\n" + chunk)
            if is_word(token) and token.lower() not in STOP
        )
    keo_mean = sum(keo_words) / len(keo_words)
    chunk_mean = sum(chunk_words) / len(chunk_words)
    marked = rate(marked_tokens)
    base = rate(base_tokens)
    return {
        "n_pairs": len(pack["items"]),
        "keo_mean_words": round(keo_mean, 1),
        "chunk_mean_words": round(chunk_mean, 1),
        "keo_over_chunk": round(keo_mean / chunk_mean, 3),
        "identifier_rate_all_words": round(base["rate"], 3),
        "identifier_rate_highlighted": round(marked["rate"], 3),
        "highlighted_tokens": marked["n"],
        "keo_highlighted_identifier_rate": round(rate(keo_marked)["rate"], 3),
        "chunk_highlighted_identifier_rate": round(rate(chunk_marked)["rate"], 3),
        "highlight_exceeds_base": marked["rate"] > base["rate"],
    }


def main() -> None:
    report = analyze()
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
