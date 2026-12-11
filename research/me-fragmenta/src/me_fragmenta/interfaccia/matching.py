from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from fragmenta import FragmentMatcher, load_rgba

from ..benchmark.dataset import load_synthetic_samples
from ..config import Settings
from ..models import SyntheticSample
from ..storage import DataPaths


@dataclass(frozen=True)
class RankedNeighbor:
    candidate: int
    score: float
    file: str
    is_ground_truth: bool


@dataclass(frozen=True)
class FragmentInfo:
    id: int
    file: str
    label: str


@dataclass(frozen=True)
class DocumentMatchResult:
    sample_id: str
    source_catalog_id: str
    n_fragments: int
    n_joins: int
    elapsed_s: float
    fragments: tuple[FragmentInfo, ...]
    rankings: dict[int, tuple[RankedNeighbor, ...]]
    query_hit_at_5: float


class MatchService:
    """Carica campioni sintetici ed esegue Fragmenta per l'interfaccia demo."""

    def __init__(self, *, data_root: Path | None = None, top_k: int = 5) -> None:
        settings = Settings.from_env(data_root=data_root)
        self._paths = DataPaths(settings)
        self._top_k = top_k
        self._samples: dict[str, SyntheticSample] = {}
        self._cache: dict[str, DocumentMatchResult] = {}
        self._reload_samples()

    @property
    def synthetic_root(self) -> Path:
        return self._paths.synthetic

    def _reload_samples(self) -> None:
        self._samples = {
            sample.synthetic_id: sample
            for sample in load_synthetic_samples(self._paths.synthetic)
        }

    def list_samples(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for sample_id in sorted(self._samples):
            sample = self._samples[sample_id]
            rows.append(
                {
                    "sample_id": sample.synthetic_id,
                    "source_catalog_id": sample.source_catalog_id,
                    "fragments": len(sample.fragments),
                    "joins": len(sample.joins),
                    "difficulty": sample.difficulty,
                }
            )
        return rows

    def fragment_path(self, sample_id: str, filename: str) -> Path:
        if sample_id not in self._samples:
            raise KeyError(sample_id)
        sample = self._samples[sample_id]
        allowed = {record.file for record in sample.fragments}
        if filename not in allowed:
            raise FileNotFoundError(filename)
        path = self.synthetic_root / sample_id / "fragments" / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def match_document(self, sample_id: str, *, force: bool = False) -> DocumentMatchResult:
        if not force and sample_id in self._cache:
            return self._cache[sample_id]
        if sample_id not in self._samples:
            raise KeyError(sample_id)

        sample = self._samples[sample_id]
        frag_dir = self.synthetic_root / sample_id / "fragments"
        paths = [frag_dir / record.file for record in sample.fragments]
        images = [load_rgba(path) for path in paths]

        started = time.perf_counter()
        run = FragmentMatcher().match(images)
        elapsed_s = time.perf_counter() - started

        gt_neighbors = _ground_truth_neighbors(sample)
        file_by_id = {record.id: record.file for record in sample.fragments}

        rankings: dict[int, tuple[RankedNeighbor, ...]] = {}
        hits = 0
        queries_with_neighbors = 0
        for query in range(len(sample.fragments)):
            neighbors = gt_neighbors.get(query, set())
            if neighbors:
                queries_with_neighbors += 1
            ranked: list[RankedNeighbor] = []
            for match in run.rankings.get(query, [])[: self._top_k]:
                ranked.append(
                    RankedNeighbor(
                        candidate=match.candidate,
                        score=float(match.score),
                        file=file_by_id[match.candidate],
                        is_ground_truth=match.candidate in neighbors,
                    )
                )
            rankings[query] = tuple(ranked)
            if neighbors and any(item.is_ground_truth for item in ranked):
                hits += 1

        query_hit_at_5 = (
            hits / queries_with_neighbors if queries_with_neighbors else 0.0
        )

        fragments = tuple(
            FragmentInfo(
                id=record.id,
                file=record.file,
                label=f"Frammento {record.id}",
            )
            for record in sample.fragments
        )

        result = DocumentMatchResult(
            sample_id=sample.synthetic_id,
            source_catalog_id=sample.source_catalog_id,
            n_fragments=len(sample.fragments),
            n_joins=len(sample.joins),
            elapsed_s=elapsed_s,
            fragments=fragments,
            rankings=rankings,
            query_hit_at_5=query_hit_at_5,
        )
        self._cache[sample_id] = result
        return result

    def top_neighbors(self, sample_id: str, query_id: int) -> tuple[RankedNeighbor, ...]:
        result = self.match_document(sample_id)
        if query_id not in result.rankings:
            raise KeyError(query_id)
        return result.rankings[query_id]

    def result_to_dict(self, result: DocumentMatchResult) -> dict[str, object]:
        return {
            "sample_id": result.sample_id,
            "source_catalog_id": result.source_catalog_id,
            "n_fragments": result.n_fragments,
            "n_joins": result.n_joins,
            "elapsed_s": round(result.elapsed_s, 3),
            "query_hit_at_5": round(result.query_hit_at_5, 3),
            "fragments": [
                {"id": frag.id, "file": frag.file, "label": frag.label}
                for frag in result.fragments
            ],
            "rankings": {
                str(query): [
                    {
                        "candidate": item.candidate,
                        "score": round(item.score, 4),
                        "file": item.file,
                        "is_ground_truth": item.is_ground_truth,
                    }
                    for item in neighbors
                ]
                for query, neighbors in result.rankings.items()
            },
        }


def _ground_truth_neighbors(sample: SyntheticSample) -> dict[int, set[int]]:
    neighbors: dict[int, set[int]] = {record.id: set() for record in sample.fragments}
    for join in sample.joins:
        neighbors[join.a].add(join.b)
        neighbors[join.b].add(join.a)
    return neighbors
