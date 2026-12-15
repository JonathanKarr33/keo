"""Code for the review gaps that are checks, not new retrieval methods.

Three operations the reviews asked for and the main pipeline did not expose:

- Whether a source record actually contains both endpoints of an edge.
  Entity-pair overlap with an external annotation does not answer that.
- A label-stripped copy of the *same* graph (same nodes, same endpoints).
  Stripping only at verbalization time, or on a larger graph from another
  extractor, confounds relation semantics with graph identity.
- Anchors for the 1–5 holistic rubric, and the subset of items where two
  judges disagree, which is the set an expert follow-up should rate.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx

_TOKEN = re.compile(r"[a-z0-9]+")

# What separates adjacent scores. Judges were previously told only "1-5".
HOLISTIC_ANCHORS: Dict[str, Dict[int, str]] = {
    "Global Perspective": {
        1: "One incident or component, with no dataset-wide pattern.",
        2: "A few cases, but the pattern is local or implied.",
        3: "A stated pattern that covers more than one record, with gaps.",
        4: "A pattern tied to several distinct records or failure modes.",
        5: "A dataset-wide pattern, with the scope and the exceptions named.",
    },
    "Theme Identification": {
        1: "No theme, or a theme the question did not ask for.",
        2: "A theme is named but not tied to the records.",
        3: "The main theme is named and partly supported.",
        4: "Major themes are named and distinguished from each other.",
        5: "Themes are named, ordered, and separated from one-off events.",
    },
    "Synthesis Quality": {
        1: "Restates one snippet, or contradicts itself.",
        2: "Lists facts without connecting them.",
        3: "Connects facts, but misses an obvious link or double-counts one.",
        4: "Connects records into one account a maintainer could use.",
        5: "One account, with conflicts between records resolved or flagged.",
    },
    "Strategic Value": {
        1: "No action, priority, or decision a maintainer could take.",
        2: "A generic warning that would fit almost any question.",
        3: "A relevant next step, weakly tied to the cited failures.",
        4: "A next step that follows from the cited failures.",
        5: "A prioritized action, including what would be unsafe to skip.",
    },
    "Pattern Recognition": {
        1: "No relationship among parts, conditions, or failures.",
        2: "A relationship is asserted without the linking facts.",
        3: "One relationship is identified and partly supported.",
        4: "Dependencies among parts, conditions, and outcomes are laid out.",
        5: "Dependencies are laid out, including which link is only associative.",
    },
}


def _tokens(text: str) -> List[str]:
    return _TOKEN.findall((text or "").lower())


def _phrase_in_record(phrase: str, record_tokens: Sequence[str]) -> bool:
    """Contiguous token match. Short tokens (a, of) never count as support."""
    parts = [t for t in _tokens(phrase) if len(t) >= 3]
    if not parts:
        return False
    if len(parts) == 1:
        return parts[0] in record_tokens
    record = list(record_tokens)
    n = len(parts)
    return any(record[i : i + n] == parts for i in range(len(record) - n + 1))


def _content_tokens(phrase: str) -> List[str]:
    return [t for t in _tokens(phrase) if len(t) >= 3]


def _tokens_covered(phrase: str, record_tokens: Sequence[str]) -> bool:
    """Every content token of the phrase occurs in the record, in any order."""
    parts = _content_tokens(phrase)
    if not parts:
        return False
    present = set(record_tokens)
    return all(part in present for part in parts)


def edge_supported_by_record(
    head: str,
    tail: str,
    record: str,
    relation: str = "",
) -> Dict[str, Any]:
    """Whether the source narrative contains the edge's two endpoints.

    ``supported`` requires each endpoint as a contiguous phrase. ``loose_supported``
    requires only that every content token of each endpoint occur somewhere in
    the record. A swapped or split mention can pass the loose check and fail
    the strict one. The relation string is reported separately and does not
    decide either flag.
    """
    record_tokens = _tokens(record)
    head_ok = _phrase_in_record(head, record_tokens)
    tail_ok = _phrase_in_record(tail, record_tokens)
    head_loose = _tokens_covered(head, record_tokens)
    tail_loose = _tokens_covered(tail, record_tokens)
    relation_ok = _phrase_in_record(relation, record_tokens) if relation else False
    return {
        "head_in_record": head_ok,
        "tail_in_record": tail_ok,
        "supported": head_ok and tail_ok,
        "loose_supported": head_loose and tail_loose,
        "relation_attested": relation_ok,
    }


def support_rate(edges: Iterable[Mapping[str, str]]) -> Dict[str, Any]:
    """Aggregate ``edge_supported_by_record`` over edges that carry ``record`` text.

    Each item needs ``head``, ``tail``, and ``record``. ``relation`` is optional.
    """
    rows = []
    for edge in edges:
        verdict = edge_supported_by_record(
            str(edge.get("head", "")),
            str(edge.get("tail", "")),
            str(edge.get("record", "")),
            str(edge.get("relation", "") or ""),
        )
        rows.append(verdict)
    n = len(rows)
    supported = sum(1 for r in rows if r["supported"])
    loose = sum(1 for r in rows if r["loose_supported"])
    return {
        "n_edges": n,
        "n_supported": supported,
        "n_loose_supported": loose,
        "support_rate": (supported / n) if n else 0.0,
        "loose_support_rate": (loose / n) if n else 0.0,
        "rows": rows,
    }


def supported_subgraph(graph: nx.Graph, records: Mapping[str, str] | None = None) -> nx.Graph:
    """Copy of ``graph`` containing only edges the source text supports strictly.

    An edge with no source text is dropped. Node attributes of surviving
    endpoints are kept. This is the graph a shuffle should be repeated on
    once support has been checked.
    """
    kept = graph.__class__()
    kept.add_nodes_from(graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        text = str(data.get("record") or data.get("source_text") or data.get("narrative") or "")
        if not text and records:
            rid = str(data.get("record_id") or data.get("incident_id") or data.get("source_id") or "")
            text = records.get(rid, "")
        relation = str(data.get("relation") or data.get("relationship") or data.get("label") or "")
        verdict = edge_supported_by_record(str(u), str(v), text, relation)
        if verdict["supported"]:
            kept.add_edge(u, v, **dict(data))
    isolated = [n for n in list(kept.nodes()) if kept.degree(n) == 0]
    kept.remove_nodes_from(isolated)
    return kept


_RELATION_KEYS = ("relation", "relationship", "relations", "label", "type")


def copy_with_relations_stripped(graph: nx.Graph, blank: str = "related_to") -> nx.Graph:
    """Same nodes and endpoints, relation attributes replaced.

    Weights and every non-relation attribute stay. This is the control that
    keeps the graph identical except for label semantics.
    """
    stripped = graph.copy()
    for u, v, data in stripped.edges(data=True):
        for key in _RELATION_KEYS:
            if key in data:
                data[key] = blank
        if not any(key in data for key in _RELATION_KEYS):
            data["relation"] = blank
    return stripped


# Fact and reasoning items on GraphRAG-Bench medical. Not the aviation rubric.
# The judge sees the question, the candidate, and the reference answer.
# These five scores are not pooled with Global Perspective or the other aviation criteria.
MEDICAL_CRITERIA = (
    "Coverage",
    "Consistency",
    "Directness",
    "Specificity",
    "Restraint",
)

MEDICAL_ANCHORS: Dict[str, Dict[int, str]] = {
    "Coverage": {
        1: "None of the reference facts are in the candidate.",
        2: "One minor fragment of the reference is present.",
        3: "About half of the reference facts are present.",
        4: "Most reference facts are present and one is missing.",
        5: "The reference facts are present, including the qualifiers.",
    },
    "Consistency": {
        1: "The candidate contradicts a reference fact.",
        2: "The candidate conflicts with a qualifier in the reference.",
        3: "No direct contradiction, but a reference fact is distorted.",
        4: "Compatible with the reference. Wording may differ.",
        5: "No conflict with the reference.",
    },
    "Directness": {
        1: "The candidate answers a different question.",
        2: "The candidate stays on a nearby topic and misses the question.",
        3: "The candidate answers the question and then drifts.",
        4: "The candidate answers the question with little extra.",
        5: "The candidate answers the question asked and stops.",
    },
    "Specificity": {
        1: "Names, numbers, and frequencies in the reference are all dropped.",
        2: "One specific from the reference is kept and the rest are dropped.",
        3: "Some specifics are kept and others are replaced by generics.",
        4: "The reference specifics are kept, with one generic substitution.",
        5: "The names, numbers, and frequencies in the reference are kept.",
    },
    "Restraint": {
        1: "An added claim changes the diagnosis, treatment, or risk.",
        2: "Several medical claims are added that the reference does not make.",
        3: "One medical claim is added that the reference does not make.",
        4: "Added wording does not change the medical claim.",
        5: "Nothing is added that changes the medical claim.",
    },
}


def medical_anchor_block() -> str:
    """Anchors for the medical reference rubric. Not the aviation block."""
    lines = ["Score anchors (use these, not an impression of fluency):"]
    for name, levels in MEDICAL_ANCHORS.items():
        lines.append(f"{name}:")
        for score in range(1, 6):
            lines.append(f"  {score} = {levels[score]}")
    return "\n".join(lines)


def empty_medical_scores() -> Dict[str, float]:
    """Anchors for a blank candidate. No model call, and not a midpoint fill-in.

    Coverage, directness, and specificity are 1 because none of the reference
    is present. Consistency is 5 because a blank candidate does not contradict
    the reference. Restraint is 5 because it adds no medical claim.
    """
    return {
        "coverage": 1.0,
        "consistency": 5.0,
        "directness": 1.0,
        "specificity": 1.0,
        "restraint": 5.0,
    }


def medical_judge_messages(question: str, answer: str, reference: str) -> List[Dict[str, str]]:
    """Prompt for one medical item. Higher is better on every criterion."""
    prompt = f"""Score this candidate answer to a medical question. The reference answer states the facts the question asks for.

Question: {question}
Reference answer: {reference}
Candidate answer: {answer}

This is a medical question with a short reference. Score only the five criteria below.
If the candidate answer is empty, still emit all five lines: Coverage 1, Consistency 5, Directness 1, Specificity 1, Restraint 5.

Rate each criterion from 1 to 5. Use the anchors. A fluent candidate that misses the reference does not get a high score. Higher is better on every criterion.

1. COVERAGE: Are the reference facts in the candidate?
2. CONSISTENCY: Does the candidate avoid contradicting the reference?
3. DIRECTNESS: Does the candidate answer the question that was asked?
4. SPECIFICITY: Are the reference names, numbers, and frequencies kept?
5. RESTRAINT: Does the candidate avoid adding medical claims the reference does not make?

{medical_anchor_block()}

Format each line as the criterion name, a colon, the score, then a short explanation:
Coverage: [score] - [explanation]
Consistency: [score] - [explanation]
Directness: [score] - [explanation]
Specificity: [score] - [explanation]
Restraint: [score] - [explanation]
"""
    return [
        {
            "role": "system",
            "content": (
                "You score a medical answer against a short reference. "
                "Use only Coverage, Consistency, Directness, Specificity, and Restraint."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def holistic_anchor_block() -> str:
    """Text appended to the holistic judge prompt so 1 and 5 are not free choices."""
    lines = ["Score anchors (use these, not an impression of fluency):"]
    for name, levels in HOLISTIC_ANCHORS.items():
        lines.append(f"{name}:")
        for score in range(1, 6):
            lines.append(f"  {score} = {levels[score]}")
    return "\n".join(lines)


def select_judge_disagreements(
    rows: Sequence[Mapping[str, Any]],
    judge_a: str,
    judge_b: str,
    min_gap: float = 0.5,
) -> List[Dict[str, Any]]:
    """Items where two judges' overall scores differ by at least ``min_gap``.

    Each row is one question. Scores live under ``judges[name]`` as a number,
    or as a dict with ``overall``. Rows missing either judge are skipped.
    The result is sorted by absolute gap, largest first: that is the expert
    queue for the Haiku/Sonnet reversal, not a random 40-pair sample.
    """
    picked: List[Dict[str, Any]] = []
    for row in rows:
        judges = row.get("judges") or {}
        a = _overall(judges.get(judge_a))
        b = _overall(judges.get(judge_b))
        if a is None or b is None:
            continue
        gap = b - a
        if abs(gap) + 1e-9 < min_gap:
            continue
        picked.append({
            "id": row.get("id"),
            "question": row.get("question", ""),
            "judge_a": judge_a,
            "judge_b": judge_b,
            "score_a": a,
            "score_b": b,
            "gap": gap,
            "abs_gap": abs(gap),
        })
    picked.sort(key=lambda r: r["abs_gap"], reverse=True)
    return picked


def _overall(value: Any) -> Optional[float]:
    if isinstance(value, Mapping):
        value = value.get("overall", value.get("score"))
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def closed_book_judge_record(question: Mapping[str, Any], answer: str) -> Dict[str, Any]:
    """An answer record the existing rubric can score, with empty retrieved context.

    Closed-book overlap with the corpus is a contamination check. It is not a
    quality score. This record is what lets the same judge score the no-retrieval
    arm beside graph and chunk answers.
    """
    return {
        "id": question.get("id"),
        "question": question.get("question", ""),
        "answer": answer,
        "method": "closed_book",
        "context": "",
        "retrieved_context": "",
    }
