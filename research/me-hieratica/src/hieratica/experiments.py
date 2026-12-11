"""Experiment sweeps and error-complementarity analysis for Hieratica v3."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .benchmark import BenchmarkMetrics, evaluate_leave_one_out
from .data import TabinDataset
from .matcher import MatchConfig, MatcherMode, match_sign


@dataclass(frozen=True)
class ExperimentResult:
    name: str
    metrics: BenchmarkMetrics
    config: MatchConfig | None


def evaluate_leave_text_out(
    dataset: TabinDataset,
    *,
    mode: MatcherMode,
    sample_size: int | None = 200,
    seed: int = 42,
    config: MatchConfig | None = None,
) -> BenchmarkMetrics:
    """Hold out all signs from the query's text_id during matching."""
    rng = np.random.default_rng(seed)
    eligible = np.array(
        [
            i
            for i in range(dataset.size)
            if int(np.sum(dataset.text_ids == dataset.text_ids[i])) > 1
        ]
    )
    if eligible.size == 0:
        raise ValueError("No multi-instance text groups in dataset")

    indices = eligible
    if sample_size is not None and sample_size < len(indices):
        indices = rng.choice(indices, size=sample_size, replace=False)

    cfg = config or MatchConfig()
    retrieval_ranks: list[int] = []
    prediction_hits: list[bool] = []

    for query_index in indices:
        query_index = int(query_index)
        query_text = int(dataset.text_ids[query_index])
        extra_mask = dataset.text_ids != query_text
        result = match_sign(
            dataset,
            query_index,
            mode=mode,
            config=cfg,
            extra_mask=extra_mask,
        )
        query_code = str(dataset.sign_codes[query_index])
        codes = dataset.sign_codes[result.ranked_indices]
        matches = np.flatnonzero(codes == query_code)
        rank = int(matches[0]) + 1 if matches.size else len(result.ranked_indices) + 1
        retrieval_ranks.append(rank)
        prediction_hits.append(result.predicted_sign_code == query_code)

    ranks_arr = np.array(retrieval_ranks, dtype=np.int32)
    return BenchmarkMetrics(
        sample_size=len(indices),
        prediction_top1=float(np.mean(prediction_hits) * 100.0),
        retrieval_top1=float(np.mean(ranks_arr <= 1) * 100.0),
        retrieval_top3=float(np.mean(ranks_arr <= 3) * 100.0),
        retrieval_top10=float(np.mean(ranks_arr <= 10) * 100.0),
    )


def analyze_error_complementarity(
    dataset: TabinDataset,
    indices: np.ndarray,
    *,
    cfg: MatchConfig | None = None,
) -> dict[str, float | int]:
    """Measure how often PLUS and IDM errors are disjoint (oracle ceiling)."""
    cfg = cfg or MatchConfig()
    plus_ok = idm_ok = both_ok = neither_ok = 0
    oracle_ok = 0
    n = len(indices)

    for query_index in indices:
        query_index = int(query_index)
        code = str(dataset.sign_codes[query_index])
        plus_pred = match_sign(
            dataset, query_index, mode=MatcherMode.PLUS, config=cfg
        ).predicted_sign_code
        idm_pred = match_sign(
            dataset,
            query_index,
            mode=MatcherMode.PAPYRUS_IDM,
            config=MatchConfig(use_fft=False),
        ).predicted_sign_code
        p_hit = plus_pred == code
        i_hit = idm_pred == code
        if p_hit and i_hit:
            both_ok += 1
        elif p_hit:
            plus_ok += 1
        elif i_hit:
            idm_ok += 1
        else:
            neither_ok += 1
        if p_hit or i_hit:
            oracle_ok += 1

    return {
        "sample_size": n,
        "both_correct": both_ok,
        "only_plus_correct": plus_ok,
        "only_idm_correct": idm_ok,
        "both_wrong": neither_ok,
        "oracle_ensemble_top1_pct": round(oracle_ok / n * 100.0, 4),
        "plus_alone_pct": round((both_ok + plus_ok) / n * 100.0, 4),
        "idm_alone_pct": round((both_ok + idm_ok) / n * 100.0, 4),
    }


def run_priority_sweep(
    dataset: TabinDataset,
    *,
    sample_size: int = 500,
    seed: int = 42,
) -> list[ExperimentResult]:
    """Incremental v3 priority features vs baseline (all flags off)."""
    baseline = MatchConfig(
        use_meta_stacking=False,
        use_post_retrieval_decision=False,
        adaptive_retrieval_depth=False,
        retrieval_graph_rerank_k=0,
        use_chamfer_decision=False,
        multi_prototype_k=1,
        use_topology_decision=False,
    )
    specs: list[tuple[str, MatchConfig]] = [
        ("v3_baseline", baseline),
        (
            "p1_meta_stacking",
            replace(baseline, use_meta_stacking=True),
        ),
        (
            "p1_meta_post_retrieval",
            replace(
                baseline,
                use_meta_stacking=True,
                use_post_retrieval_decision=True,
            ),
        ),
        (
            "p2_adaptive_graph",
            replace(
                baseline,
                use_meta_stacking=True,
                use_post_retrieval_decision=True,
                adaptive_retrieval_depth=True,
                retrieval_graph_rerank_k=30,
            ),
        ),
        (
            "p3_chamfer",
            replace(
                baseline,
                use_meta_stacking=True,
                use_post_retrieval_decision=True,
                adaptive_retrieval_depth=True,
                retrieval_graph_rerank_k=30,
                use_chamfer_decision=True,
            ),
        ),
        (
            "p5_multi_proto_topo",
            replace(
                baseline,
                use_meta_stacking=True,
                use_post_retrieval_decision=True,
                adaptive_retrieval_depth=True,
                retrieval_graph_rerank_k=30,
                use_chamfer_decision=True,
                multi_prototype_k=2,
                use_topology_decision=True,
            ),
        ),
        ("v3_full_defaults", MatchConfig()),
        (
            "v3_ret_adaptive",
            MatchConfig(
                adaptive_retrieval_depth=True,
                retrieval_graph_rerank_k=30,
            ),
        ),
    ]
    results: list[ExperimentResult] = []
    for name, cfg in specs:
        metrics = evaluate_leave_one_out(
            dataset,
            mode=MatcherMode.PLUS,
            sample_size=sample_size,
            seed=seed,
            config=cfg,
        )
        results.append(ExperimentResult(name, metrics, cfg))
    return results


def run_v3_sweep(
    dataset: TabinDataset,
    *,
    sample_size: int = 500,
    seed: int = 42,
) -> list[ExperimentResult]:
    """Benchmark PLUS baseline, IDM, and v3 variants."""
    specs: list[tuple[str, MatcherMode, MatchConfig | None]] = [
        ("plus_v2", MatcherMode.PLUS_V2, None),
        ("plus_v3_ensemble", MatcherMode.PLUS_V3, None),
        ("papyrus_idm", MatcherMode.PAPYRUS_IDM, MatchConfig(use_fft=False)),
        (
            "plus_v3_pool45",
            MatcherMode.PLUS_V3,
            MatchConfig(hybrid_idm_pool=45),
        ),
    ]
    results: list[ExperimentResult] = []
    for name, mode, cfg in specs:
        metrics = evaluate_leave_one_out(
            dataset, mode=mode, sample_size=sample_size, seed=seed, config=cfg
        )
        results.append(ExperimentResult(name, metrics, cfg))
    return results


def run_experiment_suite(
    dataset: TabinDataset,
    *,
    sample_size: int = 500,
    seed: int = 42,
) -> list[ExperimentResult]:
    return run_v3_sweep(dataset, sample_size=sample_size, seed=seed)


def save_v3_experiment_report(
    results: list[ExperimentResult],
    complementarity: dict[str, float | int],
    path: Path,
) -> None:
    payload = {
        "complementarity": complementarity,
        "results": [
            {
                "name": r.name,
                "metrics": r.metrics.as_dict(),
                "config": r.config.__dict__ if r.config else None,
            }
            for r in results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
