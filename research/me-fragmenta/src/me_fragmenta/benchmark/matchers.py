from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np

from .dataset import PoolFragment, contour_from_alpha, load_fragment_rgba


@dataclass
class MatcherStats:
    pair_evaluations: int = 0
    contact_hypotheses: int = 0
    elapsed_s: float = 0.0


class JoinMatcher(ABC):
    name: str

    @abstractmethod
    def score(self, query: PoolFragment, candidate: PoolFragment) -> float:
        """Higher is a better join hypothesis."""

    def reset_stats(self) -> MatcherStats:
        return MatcherStats()

    def stats(self) -> MatcherStats:
        return MatcherStats()


@dataclass
class RandomMatcher(JoinMatcher):
    name: str = "random"
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def score(self, query: PoolFragment, candidate: PoolFragment) -> float:
        return float(self._rng.random())


@dataclass
class AreaBboxMatcher(JoinMatcher):
    """Cheap baseline: similar area and aspect ratio."""

    name: str = "area_bbox"
    _stats: MatcherStats = field(default_factory=MatcherStats)

    def score(self, query: PoolFragment, candidate: PoolFragment) -> float:
        self._stats.pair_evaluations += 1
        qx0, qy0, qx1, qy1 = query.bbox
        cx0, cy0, cx1, cy1 = candidate.bbox
        qw, qh = max(1, qx1 - qx0), max(1, qy1 - qy0)
        cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
        area_ratio = min(query.area_px, candidate.area_px) / max(
            1, max(query.area_px, candidate.area_px)
        )
        aspect_q = qw / qh
        aspect_c = cw / ch
        aspect_ratio = min(aspect_q, aspect_c) / max(aspect_q, aspect_c)
        return float(area_ratio * aspect_ratio)

    def stats(self) -> MatcherStats:
        return self._stats


@dataclass
class _ContourCache:
    contour: np.ndarray
    centroid: np.ndarray


@dataclass
class ContourContactMatcher(JoinMatcher):
    """
    CPU-lite variant of mesnico/papyrus-matching contact counting.
    Samples perimeter points and counts non-overlapping alignments.
    """

    name: str = "contour_contact"
    perimeter_step_px: float = 48.0
    max_point_pairs: int = 36
    pad_px: float = 12.0
    _stats: MatcherStats = field(default_factory=MatcherStats)
    _cache: dict[int, _ContourCache] = field(default_factory=dict)

    def _contour(self, fragment: PoolFragment) -> _ContourCache:
        if fragment.global_id in self._cache:
            return self._cache[fragment.global_id]
        rgba = load_fragment_rgba(fragment)
        contour = contour_from_alpha(rgba)
        if contour.shape[0] < 8:
            cached = _ContourCache(contour=contour, centroid=np.zeros(2, dtype=np.float32))
        else:
            cached = _ContourCache(
                contour=contour,
                centroid=contour.mean(axis=0).astype(np.float32),
            )
        self._cache[fragment.global_id] = cached
        return cached

    @staticmethod
    def _sample_points(contour: np.ndarray, step: float) -> np.ndarray:
        if contour.shape[0] < 3:
            return contour
        seg = np.linalg.norm(np.diff(contour, axis=0, append=contour[:1]), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] <= 1e-3:
            return contour[:1]
        samples = np.arange(0.0, cum[-1], step)
        idx = np.searchsorted(cum, samples, side="left")
        idx = np.clip(idx, 0, len(contour) - 1)
        return contour[idx]

    @staticmethod
    def _intersects(a: np.ndarray, b: np.ndarray) -> bool:
        if a.shape[0] < 3 or b.shape[0] < 3:
            return False
        a_i = a.astype(np.int32)
        b_i = b.astype(np.int32)
        area, _ = cv2.intersectConvexConvex(a_i, b_i)
        return area > 1.0

    def score(self, query: PoolFragment, candidate: PoolFragment) -> float:
        self._stats.pair_evaluations += 1
        if query.global_id == candidate.global_id:
            return -np.inf

        qa = self._contour(query)
        cb = self._contour(candidate)
        if qa.contour.shape[0] < 8 or cb.contour.shape[0] < 8:
            return 0.0

        a_pts = self._sample_points(qa.contour, self.perimeter_step_px)
        b_pts = self._sample_points(cb.contour, self.perimeter_step_px)
        if a_pts.shape[0] == 0 or b_pts.shape[0] == 0:
            return 0.0

        rng = np.random.default_rng((query.global_id + 1) * 1_000_003 + candidate.global_id)
        a_idx = rng.choice(len(a_pts), size=min(len(a_pts), 8), replace=False)
        b_idx = rng.choice(len(b_pts), size=min(len(b_pts), 8), replace=False)
        pairs = [(i, j) for i in a_idx for j in b_idx]
        if len(pairs) > self.max_point_pairs:
            pick = rng.choice(len(pairs), size=self.max_point_pairs, replace=False)
            pairs = [pairs[int(k)] for k in pick]

        good = 0
        for ai, bi in pairs:
            self._stats.contact_hypotheses += 1
            a_touch = a_pts[ai]
            b_touch = b_pts[bi]
            delta = cb.centroid + (a_touch - b_touch) - qa.centroid
            norm = float(np.linalg.norm(delta))
            if norm < 1e-6:
                continue
            delta = delta / norm
            moved_b = cb.contour + (a_touch - b_touch) + self.pad_px * delta
            if not self._intersects(qa.contour, moved_b):
                good += 1
        return float(good)

    def stats(self) -> MatcherStats:
        return self._stats


def all_matchers() -> list[JoinMatcher]:
    return [
        RandomMatcher(),
        AreaBboxMatcher(),
        ContourContactMatcher(),
    ]
