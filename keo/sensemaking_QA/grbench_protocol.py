#!/usr/bin/env python3
"""Text versus the real GRBench healthcare graph, under one character budget.

Node text is the type and name only. The graph arm then appends that node's
real neighbors. The shuffled arm keeps the relation labels and the degree, and
replaces the neighbor. This is the GRBench graph, not a chunk neighborhood
built on top of it, and it is not the Graph-CoT agent.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Sequence, Tuple

Neighbor = Tuple[str, int]


def load_graph(path: str) -> Dict[str, dict]:
    """Load one graph object, or the node-type directory written to stay under 100 MB."""
    if os.path.isdir(path):
        index_path = os.path.join(path, "index.json")
        with open(index_path) as handle:
            index = json.load(handle)
        graph = {}
        for name in index["parts"]:
            with open(os.path.join(path, name)) as handle:
                graph[name[:-5] if name.endswith(".json") else name] = json.load(handle)
        return graph
    with open(path) as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and isinstance(payload.get("parts"), list) and "nodes" in payload:
        return load_graph(os.path.dirname(path) or ".")
    return payload


def flatten_graph(payload: Dict[str, dict]) -> Tuple[List[str], List[List[Neighbor]], int]:
    """Node lines, resolved (relation, index) edges, and a count of dangling ids."""
    texts: List[str] = []
    id_to_index: Dict[str, int] = {}
    raw: List[List[Tuple[str, str]]] = []
    for bucket, nodes in payload.items():
        if not isinstance(nodes, dict):
            continue
        for nid, node in nodes.items():
            if not isinstance(node, dict):
                continue
            features = node.get("features") or {}
            name = str(features.get("name") or nid)
            ntype = str(features.get("node_type") or bucket.replace("_nodes", "").replace("_", " "))
            id_to_index[str(nid)] = len(texts)
            texts.append(f"{ntype}: {name}")
            rels: List[Tuple[str, str]] = []
            for relation, targets in (node.get("neighbors") or {}).items():
                if not isinstance(targets, list):
                    continue
                rels.extend((str(relation), str(target)) for target in targets)
            raw.append(rels)

    neighbors: List[List[Neighbor]] = []
    missing = 0
    for rels in raw:
        resolved: List[Neighbor] = []
        for relation, target in rels:
            index = id_to_index.get(target)
            if index is None:
                missing += 1
                continue
            resolved.append((relation, index))
        neighbors.append(resolved)
    return texts, neighbors, missing


def ranked_indexes(similarities: Sequence[float]) -> List[int]:
    return sorted(range(len(similarities)), key=lambda i: -float(similarities[i]))


def _append(parts: List[str], used: int, line: str, budget: int) -> int:
    if used and used + 1 + len(line) > budget:
        room = budget - used - 1
        if room >= 40:
            parts.append(line[:room])
            return budget
        return used
    parts.append(line)
    return used + len(line) + (1 if len(parts) > 1 else 0)


def build_context(
    texts: Sequence[str],
    neighbors: Sequence[Sequence[Neighbor]],
    similarities: Sequence[float],
    mode: str,
    budget: int,
    seed: int,
    seed_count: int = 3,
) -> str:
    """Fill ``budget`` characters from node names, real edges, or rewired edges."""
    ranked = ranked_indexes(similarities)
    parts: List[str] = []
    used = 0
    if mode == "text":
        for index in ranked:
            used = _append(parts, used, texts[index], budget)
            if used >= budget:
                break
        return "\n".join(parts)

    rng = random.Random(seed)
    n = len(texts)
    for index in ranked[:seed_count]:
        used = _append(parts, used, texts[index], budget)
        if used >= budget:
            break
        slots = neighbors[index]
        if mode == "graph_shuffled":
            chosen = [rng.randrange(n) for _ in slots]
            lines = [f"{relation}: {texts[j]}" for (relation, _), j in zip(slots, chosen)]
        else:
            lines = [f"{relation}: {texts[j]}" for relation, j in slots]
        for line in lines:
            used = _append(parts, used, line, budget)
            if used >= budget:
                break
    return "\n".join(parts)
