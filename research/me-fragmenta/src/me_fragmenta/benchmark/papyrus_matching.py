from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np

from ..config import Settings
from ..models import SyntheticSample
from ..storage import DataPaths
from .dataset import load_synthetic_samples
from .metrics import RetrievalMetrics, rank_mate

DEFAULT_PM_SAMPLE = "tpop.17.unknown_L2"
MODEL_URL = (
    "https://github.com/mesnico/papyrus-matching/releases/download/v0.2.0/"
    "patch-encoder-v0-2-0.ckpt"
)
MODEL_NAME = "patch-encoder-v0-2-0.ckpt"


@dataclass
class PapyrusMatchingReport:
    matcher: str
    sample_id: str
    source_catalog_id: str
    n_fragments: int
    n_pairs_computed: int
    n_joins: int
    device: str
    retrieval: dict[str, float | int]
    performance: dict[str, float | int]
    compute: dict[str, float | int]


def smallest_synthetic_sample(samples: list[SyntheticSample]) -> SyntheticSample:
    return min(samples, key=lambda sample: len(sample.fragments))


def export_for_papyrus_matching(
    sample: SyntheticSample,
    *,
    synthetic_root: Path,
    export_dir: Path,
) -> Path:
    """Copy RGBA fragments into a flat folder for papyrus-matching `compute`."""
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    frag_dir = synthetic_root / sample.synthetic_id / "fragments"
    for record in sample.fragments:
        src = frag_dir / record.file
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, export_dir / record.file)
    return export_dir


def _resolve_torch_device(requested: str | None = None) -> str:
    import torch

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _ensure_model_checkpoint(cache_dir: Path) -> Path:
    import torch

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt = cache_dir / MODEL_NAME
    if ckpt.exists():
        return ckpt
    torch.hub.download_url_to_file(MODEL_URL, str(ckpt))
    return ckpt


def run_papyrus_matching_compute(
    fragment_dir: Path,
    *,
    output_dir: Path,
    model_path: Path,
    device: str,
    num_workers: int,
    perimeter_points_distance: int = 100,
    pad: int = 20,
) -> Path:
    """Run mesnico/papyrus-matching precompute on one fragment folder (recto only)."""
    from papyrus_matching.precompute import FragmentMatcher

    recto_out = output_dir / fragment_dir.name / "recto"
    recto_out.mkdir(parents=True, exist_ok=True)
    fragment_files = sorted(
        str(path)
        for path in fragment_dir.glob("*.png")
        if "_back" not in path.stem.lower()
    )
    if len(fragment_files) < 2:
        raise RuntimeError(f"Need at least 2 fragments in {fragment_dir}")

    matcher = FragmentMatcher(
        str(model_path),
        recto_out,
        pad=pad,
        perimeter_points_distance=perimeter_points_distance,
        base_device=device,
    )
    matcher.run_all_pairs(
        fragment_paths=fragment_files,
        num_workers=num_workers,
        skip_existing=True,
    )
    return recto_out


def _fragment_stem(local_id: int) -> str:
    return f"frag_{local_id:02d}"


def _pair_h5_path(recto_dir: Path, a_id: int, b_id: int) -> Path | None:
    a = _fragment_stem(a_id)
    b = _fragment_stem(b_id)
    direct = recto_dir / f"{a}__{b}.hdf5"
    if direct.exists():
        return direct
    reverse = recto_dir / f"{b}__{a}.hdf5"
    if reverse.exists():
        return reverse
    return None


def score_pair_from_h5(h5_path: Path) -> float:
    with h5py.File(h5_path, "r") as handle:
        scores = handle["scores"][:]
    if scores.size == 0:
        return 0.0
    return float(np.mean(scores))


def build_pair_score_table(
    sample: SyntheticSample,
    recto_dir: Path,
) -> dict[tuple[int, int], float]:
    scores: dict[tuple[int, int], float] = {}
    ids = [record.id for record in sample.fragments]
    for a_id, b_id in combinations(ids, 2):
        h5_path = _pair_h5_path(recto_dir, a_id, b_id)
        if h5_path is None:
            continue
        value = score_pair_from_h5(h5_path)
        scores[(a_id, b_id)] = value
        scores[(b_id, a_id)] = value
    return scores


def evaluate_intra_document(
    sample: SyntheticSample,
    pair_scores: dict[tuple[int, int], float],
) -> RetrievalMetrics:
    """Rank true join mates among fragments of the same papyrus."""
    local_ids = [record.id for record in sample.fragments]
    metrics = RetrievalMetrics()

    for join in sample.joins:
        for query_local, mate_local in ((join.a, join.b), (join.b, join.a)):
            ranked: list[tuple[int, float]] = []
            for cand in local_ids:
                if cand == query_local:
                    continue
                ranked.append((cand, pair_scores.get((query_local, cand), 0.0)))
            rank = rank_mate(ranked, mate_local)
            metrics.update(rank, same_doc_only_top1=True)
    return metrics


def run_papyrus_matching_benchmark(
    settings: Settings,
    *,
    synthetic_id: str | None = None,
    output: Path | None = None,
    device: str | None = "auto",
    num_workers: int = 2,
    force_recompute: bool = False,
) -> PapyrusMatchingReport:
    paths = DataPaths(settings)
    samples = load_synthetic_samples(paths.synthetic)
    if not samples:
        raise RuntimeError("No synthetic samples found.")

    if synthetic_id is None:
        sample = smallest_synthetic_sample(samples)
    else:
        sample = next((s for s in samples if s.synthetic_id == synthetic_id), None)
        if sample is None:
            raise RuntimeError(f"Sample not found: {synthetic_id}")

    pm_root = paths.root / "benchmark" / "papyrus_matching"
    export_dir = pm_root / "export" / sample.synthetic_id
    results_root = pm_root / "results"
    model_cache = pm_root / "models"
    recto_dir = results_root / sample.synthetic_id / "recto"

    if force_recompute and recto_dir.exists():
        shutil.rmtree(results_root / sample.synthetic_id)

    t0 = time.perf_counter()
    export_for_papyrus_matching(
        sample,
        synthetic_root=paths.synthetic,
        export_dir=export_dir,
    )

    resolved_device = _resolve_torch_device(device)
    model_path = _ensure_model_checkpoint(model_cache)
    if not recto_dir.exists() or not any(recto_dir.glob("*.hdf5")):
        recto_dir = run_papyrus_matching_compute(
            export_dir,
            output_dir=results_root,
            model_path=model_path,
            device=resolved_device,
            num_workers=num_workers,
        )

    pair_scores = build_pair_score_table(sample, recto_dir)
    retrieval = evaluate_intra_document(sample, pair_scores)
    elapsed = time.perf_counter() - t0

    n_pairs = len(list(recto_dir.glob("*.hdf5")))
    report = PapyrusMatchingReport(
        matcher="papyrus_matching_v0.2.0",
        sample_id=sample.synthetic_id,
        source_catalog_id=sample.source_catalog_id,
        n_fragments=len(sample.fragments),
        n_pairs_computed=n_pairs,
        n_joins=len(sample.joins),
        device=resolved_device,
        retrieval=retrieval.as_dict(),
        performance={
            "wall_time_s": elapsed,
            "queries_per_s": retrieval.queries / max(elapsed, 1e-6),
        },
        compute={
            "pair_h5_files": n_pairs,
            "patch_scores_loaded": len(pair_scores),
            "num_workers": num_workers,
        },
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "protocol": {
                "task": "intra_document_join_retrieval",
                "method": "mesnico/papyrus-matching compute + patch-encoder-v0.2.0",
                "reference_repo": "https://github.com/mesnico/papyrus-matching",
                "sample_id": sample.synthetic_id,
            },
            "report": asdict(report),
            "pair_scores": {f"{a}-{b}": v for (a, b), v in sorted(pair_scores.items()) if a < b},
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return report


def run_papyrus_matching_benchmark_suite(
    settings: Settings,
    *,
    sample_ids: list[str] | None = None,
    output: Path | None = None,
    device: str | None = "auto",
    num_workers: int = 2,
    force_recompute: bool = False,
) -> dict:
    from .intra_document import (
        aggregate_neighbor_metrics,
        aggregate_retrieval_metrics,
        evaluate_pm_cached_sample,
        macro_neighbor_metrics,
        pm_sample_to_dict,
        resolve_benchmark_samples,
    )

    paths = DataPaths(settings)
    samples = resolve_benchmark_samples(
        load_synthetic_samples(paths.synthetic),
        sample_ids=sample_ids,
    )

    reports: list[PapyrusMatchingReport] = []
    pm_results = []
    total_elapsed = 0.0
    for sample in samples:
        report = run_papyrus_matching_benchmark(
            settings,
            synthetic_id=sample.synthetic_id,
            output=None,
            device=device,
            num_workers=num_workers,
            force_recompute=force_recompute,
        )
        reports.append(report)
        total_elapsed += float(report.performance["wall_time_s"])
        pm_results.append(
            evaluate_pm_cached_sample(sample, benchmark_root=paths.root / "benchmark")
        )

    neighbor = [
        item.neighbor_retrieval for item in pm_results if item.neighbor_retrieval is not None
    ]
    legacy_metrics = []
    for report in reports:
        metric = RetrievalMetrics()
        metric.queries = int(report.retrieval["queries"])
        metric.hits_at_1 = int(report.retrieval["recall_at_1"] * report.retrieval["queries"])
        metric.hits_at_5 = int(report.retrieval["recall_at_5"] * report.retrieval["queries"])
        metric.hits_at_10 = int(report.retrieval["recall_at_10"] * report.retrieval["queries"])
        metric.reciprocal_ranks = [float(report.retrieval["mrr"])] * int(report.retrieval["queries"])
        metric.same_doc_leak_hits = int(
            report.retrieval["same_doc_top1_rate"] * report.retrieval["queries"]
        )
        legacy_metrics.append(metric)

    payload = {
        "protocol": {
            "task": "intra_document_join_retrieval",
            "method": "mesnico/papyrus-matching compute + patch-encoder-v0.2.0",
            "reference_repo": "https://github.com/mesnico/papyrus-matching",
            "sample_ids": [sample.synthetic_id for sample in samples],
            "multi_document": len(samples) > 1,
        },
        "aggregate": {
            "documents": len(samples),
            "fragments": sum(report.n_fragments for report in reports),
            "joins": sum(report.n_joins for report in reports),
            "total_wall_time_s": total_elapsed,
            "neighbor_retrieval_micro": asdict(aggregate_neighbor_metrics(neighbor)),
            "neighbor_retrieval_macro": asdict(macro_neighbor_metrics(neighbor)),
            "legacy_directed_edge_retrieval": aggregate_retrieval_metrics(legacy_metrics),
        },
        "per_sample": [
            {
                "report": asdict(report),
                "pm_eval": pm_sample_to_dict(pm_result),
            }
            for report, pm_result in zip(reports, pm_results, strict=True)
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
