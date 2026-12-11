from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..config import Settings
from ..storage import DataPaths
from .dataset import build_global_pool, load_synthetic_samples
from .matchers import JoinMatcher, all_matchers
from .metrics import (
    PairwiseMetrics,
    RetrievalMetrics,
    directed_join_queries,
    positive_edge_set,
    rank_mate,
    sample_negative_pairs,
)
from .splits import document_level_split


DEFAULT_TEST_CATALOG_IDS = frozenset({"tpop.9.unknown", "tpop.24.unknown"})


@dataclass
class BenchmarkReport:
    matcher: str
    reference_method: str
    pool_fragments: int
    pool_joins: int
    test_catalog_ids: list[str]
    test_joins: int
    retrieval: dict
    pairwise: dict
    performance: dict
    compute: dict


def _score_all_candidates(
    matcher: JoinMatcher,
    query_gid: int,
    fragments: list,
    *,
    exclude_same_document: bool,
) -> list[tuple[int, float]]:
    query = fragments[query_gid]
    scores: list[tuple[int, float]] = []
    for cand in fragments:
        if cand.global_id == query_gid:
            continue
        if exclude_same_document and cand.source_catalog_id == query.source_catalog_id:
            continue
        scores.append((cand.global_id, matcher.score(query, cand)))
    return scores


def evaluate_matcher(
    matcher: JoinMatcher,
    fragments: list,
    test_joins: list,
    *,
    total_joins: int,
    pairwise_negatives: int,
    rng: np.random.Generator,
    global_pool: bool,
) -> BenchmarkReport:
    t0 = time.perf_counter()
    retrieval = RetrievalMetrics()
    pairwise = PairwiseMetrics()
    pos_edges = positive_edge_set(test_joins)

    for query_gid, mate_gid, _join in directed_join_queries(test_joins):
        scores = _score_all_candidates(
            matcher,
            query_gid,
            fragments,
            exclude_same_document=not global_pool,
        )
        rank = rank_mate(scores, mate_gid)
        top_gid = max(scores, key=lambda item: item[1])[0] if scores else -1
        top_frag = fragments[top_gid] if top_gid >= 0 else None
        same_doc_top1 = bool(
            top_frag is not None
            and top_frag.source_catalog_id == fragments[query_gid].source_catalog_id
        )
        retrieval.update(rank, same_doc_only_top1=same_doc_top1)

    pos_scores: list[float] = []
    for query_gid, mate_gid, _ in directed_join_queries(test_joins):
        pos_scores.append(matcher.score(fragments[query_gid], fragments[mate_gid]))
    threshold = float(np.median(pos_scores)) if pos_scores else 0.0

    for query_gid, mate_gid, _ in directed_join_queries(test_joins):
        score = matcher.score(fragments[query_gid], fragments[mate_gid])
        pairwise.update(score >= threshold, actual=True)

    for i, j in sample_negative_pairs(fragments, pos_edges, n_samples=pairwise_negatives, rng=rng):
        score = matcher.score(fragments[i], fragments[j])
        pairwise.update(score >= threshold, actual=False)

    elapsed = time.perf_counter() - t0
    stats = matcher.stats()
    return BenchmarkReport(
        matcher=matcher.name,
        reference_method="mesnico/papyrus-matching (contour-contact baseline, CPU)",
        pool_fragments=len(fragments),
        pool_joins=total_joins,
        test_catalog_ids=sorted({j.source_catalog_id for j in test_joins}),
        test_joins=len(test_joins),
        retrieval=retrieval.as_dict(),
        pairwise=pairwise.as_dict(),
        performance={
            "wall_time_s": elapsed,
            "queries_per_s": retrieval.queries / max(elapsed, 1e-6),
            "pair_evaluations_per_s": stats.pair_evaluations / max(elapsed, 1e-6),
        },
        compute={
            "pair_evaluations": stats.pair_evaluations,
            "contact_hypotheses": stats.contact_hypotheses,
            "avg_candidates_per_query": len(fragments) - 1,
        },
    )


def run_benchmark(
    settings: Settings,
    *,
    test_catalog_ids: set[str] | None = None,
    global_pool: bool = True,
    output: Path | None = None,
    seed: int = 42,
) -> list[BenchmarkReport]:
    """
    Join-retrieval benchmark on the synthetic pool.

    Protocol:
    - Hold out entire papyrus documents (catalog_id) for test joins.
    - Each query scores all fragments in the global pool (minus self).
    - Positives are true join mates from held-out documents only.
    """
    paths = DataPaths(settings)
    test_ids = set(test_catalog_ids or DEFAULT_TEST_CATALOG_IDS)
    samples = load_synthetic_samples(paths.synthetic)
    if not samples:
        raise RuntimeError("No synthetic samples found. Run `me-fragmenta generate` first.")

    fragments, joins = build_global_pool(samples, data_root=paths.root)
    _train_joins, test_joins, _test_fragment_ids = document_level_split(
        fragments, joins, test_catalog_ids=test_ids
    )
    if not test_joins:
        raise RuntimeError(f"No test joins for catalog ids: {sorted(test_ids)}")

    rng = np.random.default_rng(seed)
    reports: list[BenchmarkReport] = []
    for matcher in all_matchers():
        reports.append(
            evaluate_matcher(
                matcher,
                fragments,
                test_joins,
                total_joins=len(joins),
                pairwise_negatives=min(400, len(fragments) * 2),
                rng=rng,
                global_pool=global_pool,
            )
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": {
                "task": "join_retrieval_global_pool",
                "global_pool": global_pool,
                "test_catalog_ids": sorted(test_ids),
                "train_documents": sorted(
                    {f.source_catalog_id for f in fragments if f.source_catalog_id not in test_ids}
                ),
                "leakage_control": "document-level holdout; negatives include other papyri",
                "reference_repo": "https://github.com/mesnico/papyrus-matching",
            },
            "reports": [asdict(r) for r in reports],
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return reports
