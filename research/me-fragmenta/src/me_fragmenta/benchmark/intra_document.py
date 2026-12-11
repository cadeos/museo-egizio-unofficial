from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from fragmenta import FragmentMatcher, MatchRun, load_rgba

from ..models import SyntheticSample
from .metrics import RetrievalMetrics
from .papyrus_matching import build_pair_score_table, evaluate_intra_document


@dataclass(frozen=True)
class NeighborMetrics:
    queries: int
    relevant_edges: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_first_neighbor: float


@dataclass(frozen=True)
class DiagnosticMetrics:
    """Separates coarse pool coverage from fine ranking quality."""

    gt_edges: int
    coarse_recall: float
    gated_coarse_recall: float
    ranking_recall_at_5_given_gated: float
    precision_at_5: float
    query_hit_rate_at_5: float


def diagnostic_metrics(
    sample: SyntheticSample,
    *,
    coarse_pairs: set[tuple[int, int]] | frozenset[tuple[int, int]],
    gated_pairs: set[tuple[int, int]] | frozenset[tuple[int, int]],
    rankings: dict[int, list[int]],
) -> DiagnosticMetrics:
    relevant: dict[int, set[int]] = {record.id: set() for record in sample.fragments}
    for join in sample.joins:
        relevant[join.a].add(join.b)
        relevant[join.b].add(join.a)

    gt_edges = 0
    coarse_hits = 0
    gated_hits = 0
    rank_hits = 0
    precision_num = 0
    precision_den = 0
    query_hits = 0
    query_count = 0

    for query, mates in relevant.items():
        if not mates:
            continue
        query_count += 1
        ordered = rankings.get(query, [])
        top5 = ordered[:5]
        if mates.intersection(top5):
            query_hits += 1
        precision_num += len(mates.intersection(top5))
        precision_den += len(top5)
        for mate in mates:
            gt_edges += 1
            edge = (min(query, mate), max(query, mate))
            if edge in coarse_pairs:
                coarse_hits += 1
            if edge in gated_pairs:
                gated_hits += 1
                if mate in top5:
                    rank_hits += 1

    return DiagnosticMetrics(
        gt_edges=gt_edges,
        coarse_recall=coarse_hits / max(1, gt_edges),
        gated_coarse_recall=gated_hits / max(1, gt_edges),
        ranking_recall_at_5_given_gated=rank_hits / max(1, gated_hits),
        precision_at_5=precision_num / max(1, precision_den),
        query_hit_rate_at_5=query_hits / max(1, query_count),
    )


def resolve_benchmark_samples(
    samples: list[SyntheticSample],
    *,
    sample_ids: list[str] | None = None,
) -> list[SyntheticSample]:
    if not samples:
        raise RuntimeError("No synthetic samples found.")
    if sample_ids is None:
        return sorted(samples, key=lambda sample: len(sample.fragments))
    selected: list[SyntheticSample] = []
    known = {sample.synthetic_id: sample for sample in samples}
    for sample_id in sample_ids:
        sample = known.get(sample_id)
        if sample is None:
            raise RuntimeError(f"Sample not found: {sample_id}")
        selected.append(sample)
    return selected


def aggregate_diagnostic_metrics(items: list[DiagnosticMetrics]) -> DiagnosticMetrics:
    if not items:
        return DiagnosticMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gt_edges = sum(item.gt_edges for item in items)
    coarse_hits = sum(item.coarse_recall * item.gt_edges for item in items)
    gated_hits = sum(item.gated_coarse_recall * item.gt_edges for item in items)
    rank_hits = sum(
        item.ranking_recall_at_5_given_gated * item.gated_coarse_recall * item.gt_edges
        for item in items
    )
    precision = sum(item.precision_at_5 for item in items) / len(items)
    query_hit = sum(item.query_hit_rate_at_5 for item in items) / len(items)
    denom = max(1, gt_edges)
    gated_denom = max(1.0, gated_hits)
    return DiagnosticMetrics(
        gt_edges=gt_edges,
        coarse_recall=coarse_hits / denom,
        gated_coarse_recall=gated_hits / denom,
        ranking_recall_at_5_given_gated=rank_hits / gated_denom,
        precision_at_5=precision,
        query_hit_rate_at_5=query_hit,
    )


def neighbor_metrics(
    sample: SyntheticSample,
    rankings: dict[int, list[int]],
) -> NeighborMetrics:
    relevant: dict[int, set[int]] = {record.id: set() for record in sample.fragments}
    for join in sample.joins:
        relevant[join.a].add(join.b)
        relevant[join.b].add(join.a)

    hits = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks: list[float] = []
    total_relevant = sum(len(mates) for mates in relevant.values())
    for query, mates in relevant.items():
        ordered = rankings.get(query, [])
        for k in hits:
            hits[k] += len(mates.intersection(ordered[:k]))
        ranks = [ordered.index(mate) + 1 for mate in mates if mate in ordered]
        reciprocal_ranks.append(1.0 / min(ranks) if ranks else 0.0)

    denom = max(1, total_relevant)
    return NeighborMetrics(
        queries=len(relevant),
        relevant_edges=total_relevant,
        recall_at_1=hits[1] / denom,
        recall_at_3=hits[3] / denom,
        recall_at_5=hits[5] / denom,
        mrr_first_neighbor=sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)),
    )


def aggregate_neighbor_metrics(items: list[NeighborMetrics]) -> NeighborMetrics:
    if not items:
        return NeighborMetrics(0, 0, 0.0, 0.0, 0.0, 0.0)
    total_relevant = sum(item.relevant_edges for item in items)
    total_queries = sum(item.queries for item in items)
    hits = {1: 0.0, 3: 0.0, 5: 0.0}
    mrr_weighted = 0.0
    for item in items:
        hits[1] += item.recall_at_1 * item.relevant_edges
        hits[3] += item.recall_at_3 * item.relevant_edges
        hits[5] += item.recall_at_5 * item.relevant_edges
        mrr_weighted += item.mrr_first_neighbor * item.queries
    denom = max(1, total_relevant)
    return NeighborMetrics(
        queries=total_queries,
        relevant_edges=total_relevant,
        recall_at_1=hits[1] / denom,
        recall_at_3=hits[3] / denom,
        recall_at_5=hits[5] / denom,
        mrr_first_neighbor=mrr_weighted / max(1, total_queries),
    )


def macro_neighbor_metrics(items: list[NeighborMetrics]) -> NeighborMetrics:
    if not items:
        return NeighborMetrics(0, 0, 0.0, 0.0, 0.0, 0.0)
    n = len(items)
    return NeighborMetrics(
        queries=sum(item.queries for item in items),
        relevant_edges=sum(item.relevant_edges for item in items),
        recall_at_1=sum(item.recall_at_1 for item in items) / n,
        recall_at_3=sum(item.recall_at_3 for item in items) / n,
        recall_at_5=sum(item.recall_at_5 for item in items) / n,
        mrr_first_neighbor=sum(item.mrr_first_neighbor for item in items) / n,
    )


def aggregate_retrieval_metrics(items: list[RetrievalMetrics]) -> dict[str, float | int]:
    if not items:
        return RetrievalMetrics().as_dict()
    queries = sum(item.queries for item in items)
    hits_at_1 = sum(item.hits_at_1 for item in items)
    hits_at_5 = sum(item.hits_at_5 for item in items)
    hits_at_10 = sum(item.hits_at_10 for item in items)
    reciprocal_ranks = [
        value for item in items for value in item.reciprocal_ranks
    ]
    same_doc_leak_hits = sum(item.same_doc_leak_hits for item in items)
    q = max(1, queries)
    return {
        "queries": queries,
        "recall_at_1": hits_at_1 / q,
        "recall_at_5": hits_at_5 / q,
        "recall_at_10": hits_at_10 / q,
        "mrr": sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)),
        "same_doc_top1_rate": same_doc_leak_hits / q,
    }


def complete_rankings(
    sample: SyntheticSample,
    run: MatchRun,
) -> dict[int, list[int]]:
    ids = [record.id for record in sample.fragments]
    output: dict[int, list[int]] = {}
    for query in ids:
        selected = [match.candidate for match in run.rankings[query]]
        missing = [
            candidate
            for candidate in ids
            if candidate != query and candidate not in selected
        ]
        output[query] = selected + missing
    return output


def rankings_from_scores(
    sample: SyntheticSample,
    scores: dict[tuple[int, int], float],
) -> dict[int, list[int]]:
    ids = [record.id for record in sample.fragments]
    return {
        query: sorted(
            (candidate for candidate in ids if candidate != query),
            key=lambda candidate: scores.get((query, candidate), float("-inf")),
            reverse=True,
        )
        for query in ids
    }


def directed_scores_from_rankings(
    run: MatchRun,
    rankings: dict[int, list[int]],
) -> dict[tuple[int, int], float]:
    directed: dict[tuple[int, int], float] = {}
    floor = min(run.pair_scores.values(), default=0.0) - 1.0
    for query, ranking in rankings.items():
        for candidate in ranking:
            edge = (min(query, candidate), max(query, candidate))
            directed[(query, candidate)] = run.pair_scores.get(edge, floor)
    return directed


@dataclass(frozen=True)
class ThothSampleResult:
    sample_id: str
    source_catalog_id: str
    fragments: int
    joins: int
    candidate_pairs: int
    possible_pairs: int
    pair_reduction: float
    wall_time_s: float
    neighbor_retrieval: NeighborMetrics
    diagnostics: DiagnosticMetrics
    legacy_directed_edge_retrieval: dict[str, float | int]


@dataclass(frozen=True)
class PmSampleResult:
    sample_id: str
    fragments: int
    joins: int
    cached_pair_scores: int
    neighbor_retrieval: NeighborMetrics | None
    legacy_directed_edge_retrieval: dict[str, float | int] | None


def evaluate_thoth_sample(
    sample: SyntheticSample,
    *,
    synthetic_root: Path,
    candidates_per_fragment: int,
) -> tuple[MatchRun, ThothSampleResult]:
    fragment_dir = synthetic_root / sample.synthetic_id / "fragments"
    images = [load_rgba(fragment_dir / record.file) for record in sample.fragments]
    run = FragmentMatcher(candidates_per_fragment=candidates_per_fragment).match(images)
    rankings = complete_rankings(sample, run)
    directed = directed_scores_from_rankings(run, rankings)
    return run, ThothSampleResult(
        sample_id=sample.synthetic_id,
        source_catalog_id=sample.source_catalog_id,
        fragments=len(sample.fragments),
        joins=len(sample.joins),
        candidate_pairs=run.candidates.candidate_pairs,
        possible_pairs=run.candidates.possible_pairs,
        pair_reduction=run.candidates.reduction,
        wall_time_s=run.elapsed_s,
        neighbor_retrieval=neighbor_metrics(sample, rankings),
        diagnostics=diagnostic_metrics(
            sample,
            coarse_pairs=run.coarse_pairs,
            gated_pairs=run.gated_pairs,
            rankings=rankings,
        ),
        legacy_directed_edge_retrieval=evaluate_intra_document(
            sample,
            directed,
        ).as_dict(),
    )


def evaluate_pm_cached_sample(
    sample: SyntheticSample,
    *,
    benchmark_root: Path,
) -> PmSampleResult:
    recto_dir = (
        benchmark_root / "papyrus_matching" / "results" / sample.synthetic_id / "recto"
    )
    if not recto_dir.exists():
        return PmSampleResult(
            sample_id=sample.synthetic_id,
            fragments=len(sample.fragments),
            joins=len(sample.joins),
            cached_pair_scores=0,
            neighbor_retrieval=None,
            legacy_directed_edge_retrieval=None,
        )
    pair_scores = build_pair_score_table(sample, recto_dir)
    if not pair_scores:
        return PmSampleResult(
            sample_id=sample.synthetic_id,
            fragments=len(sample.fragments),
            joins=len(sample.joins),
            cached_pair_scores=0,
            neighbor_retrieval=None,
            legacy_directed_edge_retrieval=None,
        )
    rankings = rankings_from_scores(sample, pair_scores)
    return PmSampleResult(
        sample_id=sample.synthetic_id,
        fragments=len(sample.fragments),
        joins=len(sample.joins),
        cached_pair_scores=len(pair_scores) // 2,
        neighbor_retrieval=neighbor_metrics(sample, rankings),
        legacy_directed_edge_retrieval=evaluate_intra_document(
            sample,
            pair_scores,
        ).as_dict(),
    )


def thoth_sample_to_dict(result: ThothSampleResult) -> dict:
    payload = asdict(result)
    payload["neighbor_retrieval"] = asdict(result.neighbor_retrieval)
    payload["diagnostics"] = asdict(result.diagnostics)
    return payload


def pm_sample_to_dict(result: PmSampleResult) -> dict:
    payload = asdict(result)
    if result.neighbor_retrieval is not None:
        payload["neighbor_retrieval"] = asdict(result.neighbor_retrieval)
    return payload
