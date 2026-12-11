from __future__ import annotations

import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import TabinDataset, ensure_stats_dir, load_tabin_dataset
from ..matcher import MatcherMode, match_sign

_QUALITY_MODES: dict[str, MatcherMode] = {
    "fast": MatcherMode.PLUS_V3,
    "accurate": MatcherMode.PLUS_V4,
}


@dataclass(frozen=True)
class RankedCandidate:
    index: int
    sign_code: str
    image: str
    rank: int
    score: float
    is_correct_class: bool


@dataclass(frozen=True)
class SignMatchResult:
    query_index: int
    query_sign_code: str
    query_image: str
    predicted_sign_code: str
    correct_prediction: bool
    elapsed_s: float
    quality: str
    mode: str
    candidates: tuple[RankedCandidate, ...]
    retrieval_hit_at_10: bool


class MatchService:
    """Carica il dataset Tabin ed esegue Hieratica per l'interfaccia demo."""

    def __init__(
        self,
        *,
        data_root: Path,
        top_k: int = 10,
        render_scale: int = 12,
    ) -> None:
        self._data_root = data_root
        self._top_k = top_k
        self._render_scale = render_scale
        stats_dir = ensure_stats_dir(data_root)
        self._dataset: TabinDataset = load_tabin_dataset(stats_dir)
        self._by_code: dict[str, list[int]] = {}
        for i, code in enumerate(self._dataset.sign_codes):
            self._by_code.setdefault(str(code), []).append(i)

    @property
    def dataset(self) -> TabinDataset:
        return self._dataset

    def list_codes(self) -> list[dict[str, object]]:
        rows = [
            {"sign_code": code, "count": len(indices)}
            for code, indices in self._by_code.items()
        ]
        rows.sort(key=lambda row: str(row["sign_code"]))
        return rows

    def list_signs(self, sign_code: str) -> list[dict[str, object]]:
        indices = self._by_code.get(sign_code, [])
        rows: list[dict[str, object]] = []
        for idx in indices:
            record = self._dataset.records[idx]
            rows.append(
                {
                    "index": idx,
                    "image": record.image,
                    "sign_code": record.sign_code,
                    "aspect_ratio": round(float(record.aspect_ratio), 4),
                    "text_id": record.text_id,
                    "label": f"#{idx} · {record.image}",
                }
            )
        return rows

    def sample_signs(self, *, limit: int = 40, seed: int = 42) -> list[dict[str, object]]:
        rng = np.random.default_rng(seed)
        n = min(limit, self._dataset.size)
        chosen = rng.choice(self._dataset.size, size=n, replace=False)
        rows: list[dict[str, object]] = []
        for idx in sorted(int(i) for i in chosen):
            record = self._dataset.records[idx]
            rows.append(
                {
                    "index": idx,
                    "image": record.image,
                    "sign_code": record.sign_code,
                    "aspect_ratio": round(float(record.aspect_ratio), 4),
                    "text_id": record.text_id,
                    "label": f"{record.sign_code} · #{idx}",
                }
            )
        return rows

    def match(
        self,
        query_index: int,
        *,
        quality: str = "fast",
        top_k: int | None = None,
    ) -> SignMatchResult:
        if query_index < 0 or query_index >= self._dataset.size:
            raise KeyError(query_index)

        mode = _QUALITY_MODES.get(quality)
        if mode is None:
            raise ValueError(f"quality must be 'fast' or 'accurate', got {quality!r}")

        k = top_k if top_k is not None else self._top_k
        query = self._dataset.records[query_index]
        true_code = str(query.sign_code)

        t0 = time.perf_counter()
        result = match_sign(self._dataset, query_index, mode=mode)
        elapsed = time.perf_counter() - t0

        head = result.ranked_indices[:k]
        candidates: list[RankedCandidate] = []
        for rank, idx in enumerate(head, start=1):
            idx_i = int(idx)
            code = str(self._dataset.sign_codes[idx_i])
            candidates.append(
                RankedCandidate(
                    index=idx_i,
                    sign_code=code,
                    image=self._dataset.records[idx_i].image,
                    rank=rank,
                    score=round(1.0 / rank, 4),
                    is_correct_class=code == true_code,
                )
            )

        hit = any(c.is_correct_class for c in candidates)
        return SignMatchResult(
            query_index=query_index,
            query_sign_code=true_code,
            query_image=query.image,
            predicted_sign_code=result.predicted_sign_code,
            correct_prediction=result.predicted_sign_code == true_code,
            elapsed_s=round(elapsed, 3),
            quality=quality,
            mode=mode.value,
            candidates=tuple(candidates),
            retrieval_hit_at_10=hit,
        )

    def result_to_dict(self, result: SignMatchResult) -> dict[str, object]:
        return {
            "query_index": result.query_index,
            "query_sign_code": result.query_sign_code,
            "query_image": result.query_image,
            "predicted_sign_code": result.predicted_sign_code,
            "correct_prediction": result.correct_prediction,
            "elapsed_s": result.elapsed_s,
            "quality": result.quality,
            "mode": result.mode,
            "retrieval_hit_at_10": result.retrieval_hit_at_10,
            "candidates": [
                {
                    "index": c.index,
                    "sign_code": c.sign_code,
                    "image": c.image,
                    "rank": c.rank,
                    "score": c.score,
                    "is_correct_class": c.is_correct_class,
                }
                for c in result.candidates
            ],
            "dataset_size": self._dataset.size,
            "n_codes": len(self._by_code),
        }

    def render_png(self, index: int) -> bytes:
        if index < 0 or index >= self._dataset.size:
            raise KeyError(index)
        grid = self._dataset.binary_grids_20[index]
        return _grid_to_png(grid, scale=self._render_scale)


def _grid_to_png(grid: np.ndarray, *, scale: int = 12) -> bytes:
    """Encode a binary HxW grid as grayscale PNG (nearest-neighbor upscale)."""
    h, w = grid.shape
    # Ink on parchment-ish background for readability on dark UI
    ink = np.where(grid > 127, np.uint8(28), np.uint8(232))
    if scale > 1:
        ink = np.repeat(np.repeat(ink, scale, axis=0), scale, axis=1)
    out_h, out_w = ink.shape

    raw = bytearray()
    for y in range(out_h):
        raw.append(0)  # filter: None
        raw.extend(ink[y].tobytes())

    compressed = zlib.compress(bytes(raw), level=9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", out_w, out_h, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )
