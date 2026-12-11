from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fragmenta import __version__ as THOTH_VERSION

from ..config import Settings
from ..storage import DataPaths
from .dataset import load_synthetic_samples
from .intra_document import (
    PmSampleResult,
    ThothSampleResult,
    aggregate_diagnostic_metrics,
    aggregate_neighbor_metrics,
    aggregate_retrieval_metrics,
    evaluate_pm_cached_sample,
    evaluate_thoth_sample,
    macro_neighbor_metrics,
    pm_sample_to_dict,
    resolve_benchmark_samples,
    thoth_sample_to_dict,
)
from .metrics import RetrievalMetrics
from .papyrus_matching import DEFAULT_PM_SAMPLE


def _protocol_block(*, sample_ids: list[str], multi: bool) -> dict:
    return {
        "sample_ids": sample_ids,
        "multi_document": multi,
        "ground_truth": "exported-mask adjacency; no sequential fallback",
        "task": "intra_document_neighbor_retrieval",
        "note": "Neighbor recall handles fragments with multiple valid joins.",
    }


def _legacy_from_samples(thoth_results: list[ThothSampleResult]) -> dict[str, float | int]:
    total_queries = sum(
        int(item.legacy_directed_edge_retrieval["queries"]) for item in thoth_results
    )
    if total_queries == 0:
        return RetrievalMetrics().as_dict()
    hits_at_1 = sum(
        int(item.legacy_directed_edge_retrieval["recall_at_1"] * item.legacy_directed_edge_retrieval["queries"])
        for item in thoth_results
    )
    hits_at_5 = sum(
        int(item.legacy_directed_edge_retrieval["recall_at_5"] * item.legacy_directed_edge_retrieval["queries"])
        for item in thoth_results
    )
    hits_at_10 = sum(
        int(item.legacy_directed_edge_retrieval["recall_at_10"] * item.legacy_directed_edge_retrieval["queries"])
        for item in thoth_results
    )
    mrr_weighted = sum(
        item.legacy_directed_edge_retrieval["mrr"] * item.legacy_directed_edge_retrieval["queries"]
        for item in thoth_results
    )
    same_doc = sum(
        int(item.legacy_directed_edge_retrieval["same_doc_top1_rate"] * item.legacy_directed_edge_retrieval["queries"])
        for item in thoth_results
    )
    q = max(1, total_queries)
    return {
        "queries": total_queries,
        "recall_at_1": hits_at_1 / q,
        "recall_at_5": hits_at_5 / q,
        "recall_at_10": hits_at_10 / q,
        "mrr": mrr_weighted / q,
        "same_doc_top1_rate": same_doc / q,
    }


def _pm_legacy_aggregate(pm_results: list[PmSampleResult]) -> dict[str, float | int] | None:
    available = [
        item for item in pm_results if item.legacy_directed_edge_retrieval is not None
    ]
    if not available:
        return None
    metrics = []
    for item in available:
        legacy = item.legacy_directed_edge_retrieval
        assert legacy is not None
        metric = RetrievalMetrics()
        metric.queries = int(legacy["queries"])
        metric.hits_at_1 = int(legacy["recall_at_1"] * legacy["queries"])
        metric.hits_at_5 = int(legacy["recall_at_5"] * legacy["queries"])
        metric.hits_at_10 = int(legacy["recall_at_10"] * legacy["queries"])
        metric.reciprocal_ranks = [legacy["mrr"]] * int(legacy["queries"])
        metric.same_doc_leak_hits = int(legacy["same_doc_top1_rate"] * legacy["queries"])
        metrics.append(metric)
    return aggregate_retrieval_metrics(metrics)


def run_thoth_benchmark_suite(
    settings: Settings,
    *,
    sample_ids: list[str] | None = None,
    candidates_per_fragment: int = 5,
    output: Path | None = None,
) -> dict:
    paths = DataPaths(settings)
    samples = resolve_benchmark_samples(
        load_synthetic_samples(paths.synthetic),
        sample_ids=sample_ids,
    )

    thoth_results: list[ThothSampleResult] = []
    pm_results: list[PmSampleResult] = []
    for sample in samples:
        _, thoth_result = evaluate_thoth_sample(
            sample,
            synthetic_root=paths.synthetic,
            candidates_per_fragment=candidates_per_fragment,
        )
        thoth_results.append(thoth_result)
        pm_results.append(
            evaluate_pm_cached_sample(sample, benchmark_root=paths.root / "benchmark")
        )

    thoth_neighbor = [item.neighbor_retrieval for item in thoth_results]
    thoth_diagnostics = [item.diagnostics for item in thoth_results]
    pm_neighbor = [
        item.neighbor_retrieval for item in pm_results if item.neighbor_retrieval is not None
    ]
    total_wall = sum(item.wall_time_s for item in thoth_results)
    pm_cached_docs = sum(1 for item in pm_results if item.cached_pair_scores > 0)

    pm_report_path = paths.root / "benchmark" / "papyrus_matching_report.json"
    pm_full_wall_time: float | None = None
    if pm_report_path.exists() and len(samples) == 1:
        previous = json.loads(pm_report_path.read_text(encoding="utf-8"))
        value = previous.get("report", {}).get("performance", {}).get("wall_time_s")
        if value is not None:
            pm_full_wall_time = float(value)

    payload = {
        "protocol": _protocol_block(
            sample_ids=[sample.synthetic_id for sample in samples],
            multi=len(samples) > 1,
        ),
        "fragmenta": {
            "version": THOTH_VERSION,
            "candidates_per_fragment": candidates_per_fragment,
            "core": "C11 buffer-protocol kernels; zero-copy Python/C inputs",
            "coarse_index": "complementary side LSH + profile union (N>=20) + adaptive k",
            "fine_matcher": "exhaustive fine + profile blend (N<25) | + graph/mutual-NN boosts (medium N>=25) | fracture-depth fine + RRF + boosts (large docs)",
            "documents": len(samples),
            "fragments": sum(item.fragments for item in thoth_results),
            "joins": sum(item.joins for item in thoth_results),
            "candidate_pairs": sum(item.candidate_pairs for item in thoth_results),
            "possible_pairs": sum(item.possible_pairs for item in thoth_results),
            "total_wall_time_s": total_wall,
            "aggregate": {
                "neighbor_retrieval_micro": asdict(aggregate_neighbor_metrics(thoth_neighbor)),
                "neighbor_retrieval_macro": asdict(macro_neighbor_metrics(thoth_neighbor)),
                "diagnostics": asdict(aggregate_diagnostic_metrics(thoth_diagnostics)),
                "legacy_directed_edge_retrieval": _legacy_from_samples(thoth_results),
            },
            "per_sample": [thoth_sample_to_dict(item) for item in thoth_results],
        },
        "papyrus_matching": {
            "documents_with_cache": pm_cached_docs,
            "documents_requested": len(samples),
            "full_compute_wall_time_s": pm_full_wall_time,
            "aggregate": (
                {
                    "neighbor_retrieval_micro": asdict(
                        aggregate_neighbor_metrics(pm_neighbor)
                    ),
                    "neighbor_retrieval_macro": asdict(
                        macro_neighbor_metrics(pm_neighbor)
                    ),
                    "legacy_directed_edge_retrieval": _pm_legacy_aggregate(pm_results),
                }
                if pm_neighbor
                else None
            ),
            "per_sample": [pm_sample_to_dict(item) for item in pm_results],
        },
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_thoth_benchmark(
    settings: Settings,
    *,
    synthetic_id: str = DEFAULT_PM_SAMPLE,
    candidates_per_fragment: int = 5,
    output: Path | None = None,
) -> dict:
    """Backward-compatible single-document report."""
    suite = run_thoth_benchmark_suite(
        settings,
        sample_ids=[synthetic_id],
        candidates_per_fragment=candidates_per_fragment,
        output=None,
    )
    thoth = suite["fragmenta"]["per_sample"][0]
    pm = suite["papyrus_matching"]["per_sample"][0]
    pm_full_wall_time = suite["papyrus_matching"]["full_compute_wall_time_s"]
    thoth_wall = thoth["wall_time_s"]

    payload = {
        "protocol": {
            "sample_id": synthetic_id,
            "ground_truth": suite["protocol"]["ground_truth"],
            "task": suite["protocol"]["task"],
            "note": suite["protocol"]["note"],
        },
        "fragmenta": {
            "version": suite["fragmenta"]["version"],
            "core": suite["fragmenta"]["core"],
            "coarse_index": suite["fragmenta"]["coarse_index"],
            "fine_matcher": suite["fragmenta"]["fine_matcher"],
            "fragments": thoth["fragments"],
            "candidate_pairs": thoth["candidate_pairs"],
            "possible_pairs": thoth["possible_pairs"],
            "pair_reduction": thoth["pair_reduction"],
            "wall_time_s": thoth_wall,
            "neighbor_retrieval": thoth["neighbor_retrieval"],
            "legacy_directed_edge_retrieval": thoth["legacy_directed_edge_retrieval"],
        },
        "papyrus_matching": {
            "cached_pair_scores": pm["cached_pair_scores"],
            "full_compute_wall_time_s": pm_full_wall_time,
            "thoth_speedup": (
                pm_full_wall_time / thoth_wall
                if pm_full_wall_time is not None and thoth_wall > 0
                else None
            ),
            "neighbor_retrieval": pm.get("neighbor_retrieval"),
            "legacy_directed_edge_retrieval": pm.get("legacy_directed_edge_retrieval"),
        },
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
