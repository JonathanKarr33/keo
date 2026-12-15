#!/usr/bin/env python3
"""Second source check with a local entailment model, no LLM judge.

Haiku's extracted factual claims on the E4B answers are checked by
MoritzLaurer/deberta-v3-base-zeroshot-v2.0 (entailment vs not). A claim is
supported when some window of the given text entails it with probability at
least 0.5. The 0.5 cut is the model's own decision rule; nothing is fit to Haiku.

Texts checked:
  chunks        the recovered length-matched chunk window (what Haiku saw)
  graph_path    the retained graph path (what Haiku saw)
  graph_full    path + component summaries + retrieved records (what the answerer saw)

Agreement with Haiku is reported where both read the same text. The claims are
still Haiku's, so this is a second labeler on the same claim list, not a second
claim extractor.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from claim_support_rebuild import JUDGE, RUNS, bootstrap_diff, factual_claims

MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
OUT = RUNS / "nli_source_check.json"
WINDOW_TOKENS = 380
STRIDE_TOKENS = 190
THRESHOLD = 0.5


class Entailer:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model.to(self.device)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]
        self._windows: Dict[str, List[str]] = {}

    def windows(self, text: str) -> List[str]:
        if text not in self._windows:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            spans = []
            start = 0
            while True:
                spans.append(self.tok.decode(ids[start:start + WINDOW_TOKENS]))
                if start + WINDOW_TOKENS >= len(ids):
                    break
                start += STRIDE_TOKENS
            self._windows[text] = spans or [""]
        return self._windows[text]

    @torch.no_grad()
    def score(self, premise: str, claims: Sequence[str]) -> List[float]:
        best = [0.0] * len(claims)
        for window in self.windows(premise):
            batch = self.tok(
                [window] * len(claims), list(claims),
                truncation="only_first", max_length=512, padding=True, return_tensors="pt",
            ).to(self.device)
            probs = torch.softmax(self.model(**batch).logits.float(), dim=-1)[:, self.entail].tolist()
            best = [max(a, b) for a, b in zip(best, probs)]
        return best


def sensitivity(chunk_claims, path_claims, full_claims, cuts=(0.5, 0.7, 0.9, 0.97)) -> List[Dict]:
    def table(rows, cut):
        out: Dict[str, List[int]] = {}
        for c in rows:
            out.setdefault(c["question_id"], []).append(int(c["p_entail"] >= cut))
        return out

    def rate(tb):
        n = sum(len(v) for v in tb.values())
        return round(sum(sum(v) for v in tb.values()) / n, 3) if n else None

    rows = []
    for cut in cuts:
        ch, pa, fu = table(chunk_claims, cut), table(path_claims, cut), table(full_claims, cut)
        rows.append({
            "threshold": cut,
            "chunks": rate(ch), "graph_path": rate(pa), "graph_full": rate(fu),
            "chunks_minus_graph_path": bootstrap_diff(pa, ch),
            "chunks_minus_graph_full": bootstrap_diff(fu, ch),
        })
    return rows


def main() -> None:
    stack = sys.argv[1] if len(sys.argv) > 1 else "e4b"
    full = {c["question_id"]: c for c in json.loads((RUNS / "full_graph_cards.json").read_text())["stacks"][stack]["cards"]}
    chunks = {c["question_id"]: c["context"] for c in json.loads((RUNS / "chunk_cards.json").read_text())["stacks"][stack]["cards"]}
    graph_items = json.loads((JUDGE / stack / "keo_answer.json").read_text())["items"]
    chunk_items = json.loads((JUDGE / stack / "chunk_tok_answer.json").read_text())["items"]
    nli = Entailer()
    print(f"{stack} entailment on {nli.device}", flush=True)

    def run(items, text_for):
        table: Dict[str, List[int]] = {}
        agree = []
        claims_out = []
        for item in items:
            qid = item["question_id"]
            claims = factual_claims(item)
            if not claims or qid not in full:
                continue
            probs = nli.score(text_for(qid), [c["text"] for c in claims])
            bits = [int(p >= THRESHOLD) for p in probs]
            table[qid] = bits
            print(f"  {len(table)} {qid} claims={len(claims)}", flush=True)
            for claim, p, b in zip(claims, probs, bits):
                agree.append((b, int(claim["label"] == "supported")))
                claims_out.append({"question_id": qid, "text": claim["text"], "haiku": claim["label"], "p_entail": round(p, 3)})
        return table, agree, claims_out

    def rate(table):
        n = sum(len(v) for v in table.values())
        return round(sum(sum(v) for v in table.values()) / n, 3) if n else None

    def agreement(pairs):
        if not pairs:
            return None
        n = len(pairs)
        obs = sum(a == b for a, b in pairs) / n
        pa = sum(a for a, _ in pairs) / n
        pb = sum(b for _, b in pairs) / n
        exp = pa * pb + (1 - pa) * (1 - pb)
        return {"n": n, "agreement": round(obs, 3), "kappa": round((obs - exp) / (1 - exp), 3) if exp < 1 else None}

    chunk_t, chunk_agree, chunk_claims = run(chunk_items, lambda q: chunks.get(q, ""))
    path_t, path_agree, path_claims = run(graph_items, lambda q: full[q]["path"])
    full_t, _, full_claims = run(
        graph_items, lambda q: "\n".join((full[q]["path"], full[q]["community"], full[q]["records"]))
    )
    suffix = "" if stack == "e4b" else f"_{stack}"
    result = {
        "stack": stack,
        "model": MODEL,
        "threshold": THRESHOLD,
        "claims_from": "claude-haiku-4-5-20251001",
        "graph_claims_from": "keo_answer",
        "support_rate": {"chunks": rate(chunk_t), "graph_path": rate(path_t), "graph_full": rate(full_t)},
        "n_claims": {"chunks": len(chunk_claims), "graph": len(path_claims)},
        "agreement_with_haiku_same_text": {"chunks": agreement(chunk_agree), "graph_path": agreement(path_agree)},
        "paired_bootstrap": {
            "chunks_minus_graph_path": bootstrap_diff(path_t, chunk_t),
            "chunks_minus_graph_full": bootstrap_diff(full_t, chunk_t),
            "graph_full_minus_path": bootstrap_diff(path_t, full_t),
        },
        "threshold_sensitivity": sensitivity(chunk_claims, path_claims, full_claims),
        "note": (
            "Local entailment model on Haiku's claim list. Not a judge score. "
            "It accepts generic claims from unrelated record text, so the full-prompt rate is an upper bound."
        ),
    }
    (RUNS / f"nli_source_check{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    (RUNS / f"nli_source_check_claims{suffix}.json").write_text(
        json.dumps({"chunks": chunk_claims, "graph_path": path_claims, "graph_full": full_claims})
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
