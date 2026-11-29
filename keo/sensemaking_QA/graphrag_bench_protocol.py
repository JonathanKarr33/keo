#!/usr/bin/env python3
"""Graph versus text retrieval on the public GraphRAG-Bench medical corpus.

This is the paper's comparison, moved to that benchmark: the same character
budget, once filled with the nearest corpus chunks, once with the neighbors of
those chunks on a k-nearest-neighbor graph, and once with that graph rewired.
Answers are scored with ROUGE-L against the benchmark gold answers.

It does not run the GraphRAG or LightRAG codebases. The graph is a chunk
neighborhood graph over the benchmark corpus, which is the structure those
systems add on top of text, isolated from their extraction stack.
"""

from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

from external_bench import rouge_l


def chunk_corpus(text: str, size: int = 900, overlap: int = 120) -> List[str]:
    """Overlapping character windows. Empty and tiny tail pieces are dropped."""
    body = " ".join((text or "").split())
    if not body:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(body), step):
        piece = body[start:start + size].strip()
        if len(piece) >= 80:
            chunks.append(piece)
        if start + size >= len(body):
            break
    return chunks


def knn_neighbors(embeddings: np.ndarray, k: int = 4) -> List[List[int]]:
    """Undirected k nearest neighbors by cosine similarity, self excluded."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    sims = (matrix / norms) @ (matrix / norms).T
    np.fill_diagonal(sims, -np.inf)
    k = max(1, min(k, matrix.shape[0] - 1))
    neighbors = []
    for row in sims:
        chosen = np.argpartition(row, -k)[-k:]
        neighbors.append(sorted((int(i) for i in chosen), key=lambda i: -float(row[i])))
    return neighbors


def rewired_neighbors(n: int, k: int, seed: int) -> List[List[int]]:
    """Same degree, endpoints replaced. Node names (chunks) stay, pairings do not."""
    rng = random.Random(seed)
    k = max(1, min(k, n - 1))
    neighbors = []
    for i in range(n):
        pool = [j for j in range(n) if j != i]
        rng.shuffle(pool)
        neighbors.append(pool[:k])
    return neighbors


def fill_budget(chunks: Sequence[str], order: Sequence[int], budget: int) -> str:
    """Concatenate chunks in ``order`` until ``budget`` characters."""
    parts: List[str] = []
    used = 0
    seen = set()
    for index in order:
        if index in seen or index < 0 or index >= len(chunks):
            continue
        piece = chunks[index]
        if used and used + 1 + len(piece) > budget:
            room = budget - used - 1
            if room >= 80:
                parts.append(piece[:room])
            break
        parts.append(piece)
        used += len(piece) + (1 if parts[:-1] else 0)
        seen.add(index)
        if used >= budget:
            break
    return "\n".join(parts)


def retrieval_orders(
    similarities: Sequence[float],
    neighbors: Sequence[Sequence[int]],
    shuffled: Sequence[Sequence[int]],
    seed_count: int = 3,
) -> Dict[str, List[int]]:
    """Chunk order, graph order (seeds then neighbors), and rewired-graph order."""
    ranked = sorted(range(len(similarities)), key=lambda i: -float(similarities[i]))
    seeds = ranked[:seed_count]

    def expand(table: Sequence[Sequence[int]]) -> List[int]:
        order = list(seeds)
        for seed in seeds:
            order.extend(table[seed])
        return order

    return {
        "text": ranked,
        "graph": expand(neighbors),
        "graph_shuffled": expand(shuffled),
    }


def theme_members(embeddings: np.ndarray, n_themes: int, seed: int, rounds: int = 12) -> List[List[int]]:
    """Chunk indexes grouped by a few embedding centroids. That is the high level."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    points = matrix / np.maximum(norms, 1e-8)
    n = points.shape[0]
    k = max(2, min(n_themes, n))
    rng = np.random.default_rng(seed)
    centers = points[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(rounds):
        labels = (points @ centers.T).argmax(axis=1)
        for theme in range(k):
            chosen = points[labels == theme]
            if len(chosen) == 0:
                centers[theme] = points[int(rng.integers(0, n))]
                continue
            center = chosen.mean(axis=0)
            norm = float(np.linalg.norm(center))
            centers[theme] = center / norm if norm else center
    grouped: List[List[int]] = [[] for _ in range(k)]
    for index, theme in enumerate(labels.tolist()):
        grouped[int(theme)].append(index)
    return [group for group in grouped if group]


def shuffled_themes(members: Sequence[Sequence[int]], seed: int) -> List[List[int]]:
    """Same theme sizes, chunks reassigned. The broad groups no longer share a topic."""
    rng = random.Random(seed)
    flat = [index for group in members for index in group]
    rng.shuffle(flat)
    groups = []
    cursor = 0
    for group in members:
        groups.append(flat[cursor:cursor + len(group)])
        cursor += len(group)
    return groups


def _interleave(left: Sequence[int], right: Sequence[int]) -> List[int]:
    order: List[int] = []
    for pair in zip(left, right):
        order.extend(pair)
    order.extend(left[len(right):])
    order.extend(right[len(left):])
    return order


def dual_level_orders(
    similarities: Sequence[float],
    themes: Sequence[Sequence[int]],
    shuffled: Sequence[Sequence[int]],
) -> Dict[str, List[int]]:
    """LightRAG's split: specific chunks, the nearest theme, and both together.

    ``hybrid_shuffled`` keeps the specific chunks and replaces the theme with a
    reassigned group of the same size.
    """
    ranked = sorted(range(len(similarities)), key=lambda i: -float(similarities[i]))

    def nearest(groups: Sequence[Sequence[int]]) -> List[int]:
        def mean_sim(group: Sequence[int]) -> float:
            return sum(float(similarities[i]) for i in group) / len(group)

        group = max(groups, key=mean_sim)
        return sorted(group, key=lambda i: -float(similarities[i]))

    high = nearest(themes)
    high_shuffled = nearest(shuffled)
    return {
        "low": ranked,
        "high": high,
        "hybrid": _interleave(ranked, high),
        "hybrid_shuffled": _interleave(ranked, high_shuffled),
    }


def stratified_sample(rows: Sequence[dict], per_type: int, seed: int) -> List[dict]:
    """Up to ``per_type`` questions from each question_type, in a fixed order."""
    rng = random.Random(seed)
    by_type: Dict[str, List[dict]] = {}
    for row in rows:
        by_type.setdefault(str(row.get("question_type") or "unknown"), []).append(row)
    picked = []
    for name in sorted(by_type):
        group = list(by_type[name])
        rng.shuffle(group)
        picked.extend(group[:per_type])
    return picked


def score_arm(predictions: Sequence[dict], gold_by_id: Dict[str, str]) -> Dict[str, float]:
    """Mean ROUGE-L of generated_answer against the benchmark answer."""
    values = []
    for row in predictions:
        gold = gold_by_id.get(str(row.get("id")))
        if gold is None:
            continue
        values.append(rouge_l(str(row.get("generated_answer") or ""), gold))
    return {
        "n": float(len(values)),
        "rouge_l": (sum(values) / len(values)) if values else 0.0,
    }


def corpus_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
