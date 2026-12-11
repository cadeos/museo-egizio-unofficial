from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import TabinDataset
from .matcher import MatchConfig, MatcherMode, match_sign

TABIN_OCR_URL = (
    "https://github.com/jtabin/PaPYrus/raw/main/"
    "Data%20Set%20and%20Metrics/Precalculated%20OCR%20Results.zip"
)


@dataclass(frozen=True)
class BenchmarkMetrics:
    sample_size: int
    prediction_top1: float
    retrieval_top1: float
    retrieval_top3: float
    retrieval_top10: float
    singleton_excluded_prediction_top1: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "sample_size": self.sample_size,
            "prediction_top1": round(self.prediction_top1, 4),
            "retrieval_top1": round(self.retrieval_top1, 4),
            "retrieval_top3": round(self.retrieval_top3, 4),
            "retrieval_top10": round(self.retrieval_top10, 4),
            "singleton_excluded_prediction_top1": (
                round(self.singleton_excluded_prediction_top1, 4)
                if self.singleton_excluded_prediction_top1 is not None
                else None
            ),
        }


def _code_rank(query_code: str, ranked_indices: np.ndarray, dataset: TabinDataset) -> int:
    codes = dataset.sign_codes[ranked_indices]
    matches = np.flatnonzero(codes == query_code)
    if matches.size == 0:
        return len(ranked_indices) + 1
    return int(matches[0]) + 1


def _evaluate_chunk(args: tuple) -> tuple[list[int], list[bool], list[bool]]:
    dataset, indices, mode, config, sign_counts = args
    retrieval_ranks: list[int] = []
    prediction_hits: list[bool] = []
    singleton_hits: list[bool] = []
    for query_index in indices:
        query_index = int(query_index)
        result = match_sign(
            dataset,
            query_index,
            mode=mode,
            config=config,
        )
        query_code = str(dataset.sign_codes[query_index])
        retrieval_ranks.append(_code_rank(query_code, result.ranked_indices, dataset))
        prediction_hits.append(result.predicted_sign_code == query_code)
        if sign_counts[query_code] > 1:
            singleton_hits.append(result.predicted_sign_code == query_code)
    return retrieval_ranks, prediction_hits, singleton_hits


def _evaluate_indices(
    dataset: TabinDataset,
    indices: np.ndarray,
    *,
    mode: MatcherMode,
    config: MatchConfig | None,
    workers: int = 1,
) -> BenchmarkMetrics:
    sign_counts = {
        code: int(np.sum(dataset.sign_codes == code))
        for code in np.unique(dataset.sign_codes)
    }

    if workers <= 1 or len(indices) < 100:
        retrieval_ranks: list[int] = []
        prediction_hits: list[bool] = []
        singleton_hits: list[bool] = []
        for query_index in indices:
            result = match_sign(
                dataset,
                int(query_index),
                mode=mode,
                config=config,
            )
            query_code = str(dataset.sign_codes[query_index])
            retrieval_ranks.append(_code_rank(query_code, result.ranked_indices, dataset))
            prediction_hits.append(result.predicted_sign_code == query_code)
            if sign_counts[query_code] > 1:
                singleton_hits.append(result.predicted_sign_code == query_code)
    else:
        from concurrent.futures import ThreadPoolExecutor

        chunks = np.array_split(indices, workers)
        retrieval_ranks = []
        prediction_hits = []
        singleton_hits = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ranks, preds, singles in pool.map(
                _evaluate_chunk,
                [(dataset, chunk, mode, config, sign_counts) for chunk in chunks],
            ):
                retrieval_ranks.extend(ranks)
                prediction_hits.extend(preds)
                singleton_hits.extend(singles)

    ranks_arr = np.array(retrieval_ranks, dtype=np.int32)
    return BenchmarkMetrics(
        sample_size=len(indices),
        prediction_top1=float(np.mean(prediction_hits) * 100.0),
        retrieval_top1=float(np.mean(ranks_arr <= 1) * 100.0),
        retrieval_top3=float(np.mean(ranks_arr <= 3) * 100.0),
        retrieval_top10=float(np.mean(ranks_arr <= 10) * 100.0),
        singleton_excluded_prediction_top1=(
            float(np.mean(singleton_hits) * 100.0) if singleton_hits else None
        ),
    )


def evaluate_leave_one_out(
    dataset: TabinDataset,
    *,
    mode: MatcherMode,
    sample_size: int | None = 500,
    seed: int = 42,
    config: MatchConfig | None = None,
    workers: int = 1,
) -> BenchmarkMetrics:
    indices = np.arange(dataset.size)
    if sample_size is not None and sample_size < dataset.size:
        rng = np.random.default_rng(seed)
        indices = rng.choice(indices, size=sample_size, replace=False)
    return _evaluate_indices(
        dataset, indices, mode=mode, config=config, workers=workers
    )


def build_image_index(dataset: TabinDataset) -> dict[str, int]:
    return {record.image: record.index for record in dataset.records}


@dataclass(frozen=True)
class TabinPrecalcMetrics:
    sample_size: int
    prediction_top1: float
    retrieval_top1: float
    retrieval_top3: float
    retrieval_top10: float


def _normalize_image_name(name: str) -> str:
    name = name.strip()
    if not name.endswith(".png"):
        name = f"{name}.png"
    return name


def _load_tabin_query_names(fullresults_path: Path) -> list[str]:
    """Query image stems for each column in Tabin nameresults (row 0 of fullresults)."""
    with fullresults_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        row0 = next(reader)
    queries: list[str] = []
    for col in range(1, len(row0), 2):
        name = row0[col].strip()
        if name:
            queries.append(name)
    if not queries:
        raise ValueError(f"No query names found in {fullresults_path}")
    return queries


def evaluate_tabin_precalc(
    dataset: TabinDataset,
    nameresults_path: Path,
    *,
    fullresults_path: Path | None = None,
    exclude_self: bool = True,
) -> TabinPrecalcMetrics:
    """Evaluate Tabin's published IDM rankings (rand_samp2).

    PaPYrus stores nameresults transposed: each column is one query, each row is
    a rank. Query names come from row 0 of the paired ``*_fullresults.csv``.
    Published rankings include the query at rank 0; set ``exclude_self=True`` for
    LOO-comparable metrics.
    """
    if fullresults_path is None:
        fullresults_path = nameresults_path.with_name(
            nameresults_path.name.replace("_nameresults.csv", "_fullresults.csv")
        )
    if not fullresults_path.exists():
        raise FileNotFoundError(
            f"Missing {fullresults_path} (needed to map query columns; "
            "run me-hieratica fetch-data --include-ocr)"
        )

    image_to_index = build_image_index(dataset)
    query_names = _load_tabin_query_names(fullresults_path)

    rank_rows: list[list[str]] = []
    with nameresults_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) > 1:
                rank_rows.append(row)

    if not rank_rows:
        raise ValueError(f"No rankings in {nameresults_path}")

    num_queries = min(len(query_names), len(rank_rows[0]) - 1)
    prediction_hits: list[bool] = []
    retrieval_ranks: list[int] = []

    for col in range(num_queries):
        query_image = _normalize_image_name(query_names[col])
        query_idx = image_to_index.get(query_image)
        if query_idx is None:
            continue
        query_code = str(dataset.sign_codes[query_idx])
        ranked_codes: list[str] = []
        for row in rank_rows:
            if col + 1 >= len(row):
                continue
            name = row[col + 1].strip()
            if not name:
                continue
            key = _normalize_image_name(name)
            if exclude_self and key == query_image:
                continue
            idx = image_to_index.get(key)
            if idx is None:
                continue
            ranked_codes.append(str(dataset.sign_codes[idx]))
        if not ranked_codes:
            continue
        prediction_hits.append(ranked_codes[0] == query_code)
        rank = next(
            (i + 1 for i, c in enumerate(ranked_codes) if c == query_code),
            len(ranked_codes) + 1,
        )
        retrieval_ranks.append(rank)

    if not retrieval_ranks:
        raise ValueError(
            f"No overlapping images between dataset and {nameresults_path}"
        )

    ranks_arr = np.array(retrieval_ranks, dtype=np.int32)
    return TabinPrecalcMetrics(
        sample_size=len(retrieval_ranks),
        prediction_top1=float(np.mean(prediction_hits) * 100.0),
        retrieval_top1=float(np.mean(ranks_arr <= 1) * 100.0),
        retrieval_top3=float(np.mean(ranks_arr <= 3) * 100.0),
        retrieval_top10=float(np.mean(ranks_arr <= 10) * 100.0),
    )
