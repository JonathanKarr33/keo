#!/usr/bin/env python3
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
