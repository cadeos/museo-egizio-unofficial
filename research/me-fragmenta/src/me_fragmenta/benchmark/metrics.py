from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataset import LabeledJoin, PoolFragment


@dataclass
class RetrievalMetrics:
    queries: int = 0
    hits_at_1: int = 0
    hits_at_5: int = 0
    hits_at_10: int = 0
    reciprocal_ranks: list[float] = field(default_factory=list)
    same_doc_leak_hits: int = 0

    def update(self, rank: int, *, same_doc_only_top1: bool) -> None:
        self.queries += 1
        if rank == 1:
            self.hits_at_1 += 1
        if rank <= 5:
            self.hits_at_5 += 1
        if rank <= 10:
            self.hits_at_10 += 1
        self.reciprocal_ranks.append(1.0 / rank)
        if same_doc_only_top1:
            self.same_doc_leak_hits += 1

    def as_dict(self) -> dict[str, float | int]:
        q = max(1, self.queries)
        return {
            "queries": self.queries,
            "recall_at_1": self.hits_at_1 / q,
            "recall_at_5": self.hits_at_5 / q,
            "recall_at_10": self.hits_at_10 / q,
            "mrr": float(np.mean(self.reciprocal_ranks)) if self.reciprocal_ranks else 0.0,
            "same_doc_top1_rate": self.same_doc_leak_hits / q,
        }


@dataclass
class PairwiseMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, predicted: bool, actual: bool) -> None:
        if predicted and actual:
            self.tp += 1
        elif predicted and not actual:
            self.fp += 1
        elif not predicted and actual:
            self.fn += 1
        else:
            self.tn += 1

    def as_dict(self) -> dict[str, float | int]:
        precision = self.tp / max(1, self.tp + self.fp)
        recall = self.tp / max(1, self.tp + self.fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        total = self.tp + self.fp + self.fn + self.tn
        accuracy = (self.tp + self.tn) / max(1, total)
        return {
            "pairwise_accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


def rank_mate(
    scores: list[tuple[int, float]],
    mate_global_id: int,
) -> int:
    ordered = sorted(scores, key=lambda item: item[1], reverse=True)
    for rank, (gid, _) in enumerate(ordered, start=1):
        if gid == mate_global_id:
            return rank
    return len(ordered) + 1


def directed_join_queries(joins: list[LabeledJoin]) -> list[tuple[int, int, LabeledJoin]]:
    """Each undirected GT edge yields two directed retrieval queries."""
    queries: list[tuple[int, int, LabeledJoin]] = []
    for join in joins:
        queries.append((join.a_global, join.b_global, join))
        queries.append((join.b_global, join.a_global, join))
    return queries


def sample_negative_pairs(
    fragments: list[PoolFragment],
    positive_edges: set[tuple[int, int]],
    *,
    n_samples: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Cross-document and same-document non-join pairs for pairwise classification."""
    negatives: list[tuple[int, int]] = []
    attempts = 0
    max_attempts = n_samples * 40
    while len(negatives) < n_samples and attempts < max_attempts:
        attempts += 1
        i = int(rng.integers(0, len(fragments)))
        j = int(rng.integers(0, len(fragments)))
        if i == j:
            continue
        a, b = min(i, j), max(i, j)
        if (a, b) in positive_edges:
            continue
        negatives.append((i, j))
    return negatives


def positive_edge_set(joins: list[LabeledJoin]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for join in joins:
        a, b = join.a_global, join.b_global
        edges.add((min(a, b), max(a, b)))
    return edges
