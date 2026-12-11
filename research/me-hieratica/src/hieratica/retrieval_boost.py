"""Adaptive IDM retrieval depth and graph re-ranking on MSMF head."""

from __future__ import annotations

import numpy as np


def resolve_retrieval_depth(
    *,
    shallow: int,
    deep: int,
    adaptive: bool,
    idm_margin: float,
    idm_scores_head: np.ndarray | None,
    msmf_uncertain: bool,
) -> int:
    """Shallow depth by default; deep only when retrieval looks ambiguous."""
    shallow = max(0, int(shallow))
    if not adaptive or shallow <= 0:
        return shallow
    deep = max(shallow, int(deep))
    if msmf_uncertain:
        return deep
    if idm_scores_head is None or idm_scores_head.size < 2:
        return shallow
    top2 = np.partition(idm_scores_head, 1)[:2]
    gap = float(abs(top2[1] - top2[0]))
    if gap < idm_margin:
        return deep
    return shallow


def graph_rerank_head(
    head: np.ndarray,
    idm_scores: np.ndarray,
    *,
    k: int,
) -> np.ndarray:
    """Mutual-similarity boost on top-k IDM head (cheap O(k^2))."""
    if k <= 0 or head.size <= 1:
        return head
    n = min(k, head.size)
    sub_scores = idm_scores[:n].astype(np.float64)
    if n == 1:
        return head
    spread = float(np.std(sub_scores))
    tau = max(spread, 1.0)
    affinity = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            sim = np.exp(-abs(sub_scores[i] - sub_scores[j]) / tau)
            affinity[i, j] = sim
            affinity[j, i] = sim
    mutual = sub_scores.copy()
    for i in range(n):
        mutual[i] -= 0.35 * float(np.sum(affinity[i]))
    order = np.argsort(mutual)
    reranked = head.copy()
    reranked[:n] = head[order]
    return reranked


def fuse_msmf_idm_head(
    head: np.ndarray,
    idm_scores: np.ndarray,
    *,
    rrf_k: float,
    retrieval_idm_weight: float,
    graph_rerank_k: int,
) -> np.ndarray:
    """RRF fusion of MSMF order with IDM scores on head."""
    depth = head.size
    if depth == 0:
        return head
    idm_order = np.argsort(idm_scores)
    if retrieval_idm_weight <= 0.0:
        return head[idm_order]
    msmf_ranks = np.arange(depth, dtype=np.float64)
    idm_ranks = np.empty(depth, dtype=np.float64)
    idm_ranks[idm_order] = np.arange(depth, dtype=np.float64)
    fused = 1.0 / (rrf_k + msmf_ranks + 1.0) + (
        retrieval_idm_weight / (rrf_k + idm_ranks + 1.0)
    )
    fusion_order = np.argsort(-fused)
    ordered = head[fusion_order]
    ordered_idm = idm_scores[fusion_order]
    if graph_rerank_k > 0:
        ordered = graph_rerank_head(ordered, ordered_idm, k=graph_rerank_k)
    return ordered
