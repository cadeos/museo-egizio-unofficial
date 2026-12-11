from __future__ import annotations

from me_fragmenta.benchmark.intra_document import (
    NeighborMetrics,
    aggregate_neighbor_metrics,
    macro_neighbor_metrics,
)
from me_fragmenta.benchmark.metrics import rank_mate


def test_rank_mate() -> None:
    scores = [(1, 0.2), (5, 0.9), (3, 0.5)]
    assert rank_mate(scores, 5) == 1
    assert rank_mate(scores, 1) == 3


def test_aggregate_neighbor_metrics_micro_average() -> None:
    a = NeighborMetrics(
        queries=2,
        relevant_edges=4,
        recall_at_1=0.5,
        recall_at_3=0.75,
        recall_at_5=1.0,
        mrr_first_neighbor=0.6,
    )
    b = NeighborMetrics(
        queries=3,
        relevant_edges=6,
        recall_at_1=0.0,
        recall_at_3=0.5,
        recall_at_5=0.5,
        mrr_first_neighbor=0.4,
    )
    micro = aggregate_neighbor_metrics([a, b])
    assert micro.relevant_edges == 10
    assert micro.recall_at_1 == 0.2
    assert micro.recall_at_5 == 0.7
    macro = macro_neighbor_metrics([a, b])
    assert macro.recall_at_1 == 0.25
