from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GLOBAL_DIM = 24
SIDE_DIM = 12
N_SIDES = 4
FIBER_DIM = 8
DESCRIPTOR_DIM = GLOBAL_DIM + N_SIDES * SIDE_DIM + FIBER_DIM
PROFILE_LEN = 32
PROFILE_FLAT = N_SIDES * PROFILE_LEN
FIBER_START = GLOBAL_DIM + N_SIDES * SIDE_DIM
OPPOSITE_SIDES = (1, 0, 3, 2)


def adaptive_candidates_per_fragment(n_fragments: int, base_k: int) -> int:
    """Modest k scaling for large documents."""
    if n_fragments < 20:
        return min(base_k, max(1, n_fragments - 1))
    scaled = int(round(base_k + 1.2 * (n_fragments**0.5 - 20**0.5)))
    return min(n_fragments - 1, max(base_k, scaled))


@dataclass(frozen=True)
class CandidateStats:
    fragments: int
    possible_pairs: int
    candidate_pairs: int

    @property
    def reduction(self) -> float:
        if self.possible_pairs == 0:
            return 0.0
        return 1.0 - self.candidate_pairs / self.possible_pairs


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    scale = values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    values = (values - values.mean(axis=0)) / scale
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-6)


class EdgeLSHIndex:
    """Random-hyperplane LSH for sub-quadratic coarse retrieval."""

    def __init__(
        self,
        *,
        n_planes: int = 8,
        seed: int = 42,
        allow_full_scan: bool = True,
    ) -> None:
        self.n_planes = n_planes
        self.seed = seed
        self.allow_full_scan = allow_full_scan
        self._vectors: np.ndarray | None = None
        self._planes: np.ndarray | None = None
        self._codes: np.ndarray | None = None
        self._buckets: dict[int, list[int]] = {}

    def fit(self, vectors: np.ndarray) -> EdgeLSHIndex:
        values = _normalize_rows(vectors)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("vectors must be an NxD matrix with N >= 2")

        rng = np.random.default_rng(self.seed)
        self._planes = rng.standard_normal((self.n_planes, values.shape[1])).astype(np.float32)
        bits = values @ self._planes.T >= 0
        powers = (1 << np.arange(self.n_planes, dtype=np.uint64))
        codes = (bits.astype(np.uint64) * powers).sum(axis=1)

        self._vectors = values
        self._codes = codes
        self._buckets = {}
        for idx, code in enumerate(codes):
            self._buckets.setdefault(int(code), []).append(idx)
        return self

    def _candidate_ids(self, code: int, *, exclude: int | None, k: int) -> np.ndarray:
        candidates = set(self._buckets.get(code, ()))
        limit = max(k * 4, k + 8)
        for bit in range(self.n_planes):
            candidates.update(self._buckets.get(code ^ (1 << bit), ()))
            if len(candidates) >= limit:
                break
        if exclude is not None:
            candidates.discard(exclude)
        if len(candidates) < k and self._vectors is not None:
            candidates.update(range(len(self._vectors)))
            if exclude is not None:
                candidates.discard(exclude)
        return np.fromiter(candidates, dtype=np.int64)

    def _rank(self, candidate_ids: np.ndarray, query: np.ndarray, *, k: int) -> list[int]:
        if self._vectors is None:
            raise RuntimeError("index has not been fitted")
        if candidate_ids.size == 0:
            return []
        similarities = self._vectors[candidate_ids] @ query
        order = np.argsort(-similarities, kind="stable")[:k]
        return [int(candidate_ids[pos]) for pos in order]

    def query_vector(self, vector: np.ndarray, *, exclude: int | None, k: int) -> list[int]:
        if self._vectors is None or self._codes is None or self._planes is None:
            raise RuntimeError("index has not been fitted")
        k = min(max(1, k), len(self._vectors) - (0 if exclude is None else 1))
        query = _normalize_rows(vector.reshape(1, -1))[0]
        bits = query @ self._planes.T >= 0
        powers = (1 << np.arange(self.n_planes, dtype=np.uint64))
        code = int((bits.astype(np.uint64) * powers).sum())
        candidate_ids = self._candidate_ids(code, exclude=exclude, k=k)
        return self._rank(candidate_ids, query, k=k)

    def query(self, idx: int, *, k: int) -> list[int]:
        if self._vectors is None or self._codes is None:
            raise RuntimeError("index has not been fitted")
        if not 0 <= idx < len(self._vectors):
            raise IndexError(idx)
        k = min(max(1, k), len(self._vectors) - 1)
        code = int(self._codes[idx])
        candidate_ids = self._candidate_ids(code, exclude=idx, k=k)
        return self._rank(candidate_ids, self._vectors[idx], k=k)

    def candidate_pairs(self, *, k: int) -> set[tuple[int, int]]:
        if self._vectors is None:
            raise RuntimeError("index has not been fitted")
        pairs: set[tuple[int, int]] = set()
        for idx in range(len(self._vectors)):
            for candidate in self.query(idx, k=k):
                pairs.add((min(idx, candidate), max(idx, candidate)))
        return pairs


class SideAwareIndex:
    """Coarse retrieval using complementary side embeddings and fiber texture."""

    def __init__(self, *, n_planes: int = 8, seed: int = 42) -> None:
        self.n_planes = n_planes
        self.seed = seed
        self._descriptors: np.ndarray | None = None
        self._profiles: list[tuple[float, ...]] | None = None
        self._side_indices: list[EdgeLSHIndex] = []

    @staticmethod
    def _side_slice(side: int) -> slice:
        start = GLOBAL_DIM + side * SIDE_DIM
        return slice(start, start + SIDE_DIM)

    def fit(
        self,
        descriptors: np.ndarray,
        *,
        profiles: list[tuple[float, ...]] | None = None,
    ) -> SideAwareIndex:
        values = np.asarray(descriptors, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != DESCRIPTOR_DIM:
            raise ValueError(f"expected descriptors with shape Nx{DESCRIPTOR_DIM}")
        if profiles is not None and len(profiles) != len(values):
            raise ValueError("profiles length must match descriptors")
        self._descriptors = values
        self._profiles = profiles
        self._side_indices = []
        for side in range(N_SIDES):
            self._side_indices.append(
                EdgeLSHIndex(n_planes=self.n_planes, seed=self.seed + side).fit(
                    values[:, self._side_slice(side)]
                )
            )
        return self

    def complementary_score(self, left: int, right: int) -> float:
        if self._descriptors is None:
            raise RuntimeError("index has not been fitted")
        desc_a = self._descriptors[left]
        desc_b = self._descriptors[right]
        side_scores: list[float] = []
        for side in range(N_SIDES):
            opposite = OPPOSITE_SIDES[side]
            vec_a = desc_a[self._side_slice(side)]
            vec_b = desc_b[self._side_slice(opposite)]
            denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
            side_scores.append(float(vec_a @ vec_b / max(denom, 1e-6)))
        fiber_a = desc_a[FIBER_START:]
        fiber_b = desc_b[FIBER_START:]
        fiber_denom = np.linalg.norm(fiber_a) * np.linalg.norm(fiber_b)
        fiber_score = float(fiber_a @ fiber_b / max(fiber_denom, 1e-6))
        base = 0.7 * max(side_scores) + 0.3 * fiber_score
        if self._profiles is None:
            return base
        from . import _core

        profile_score = float(
            _core.profile_complementary_score(self._profiles[left], self._profiles[right])
        )
        return 0.75 * base + 0.25 * profile_score

    def _profile_top_candidates(self, frag_idx: int, *, n: int, pool_k: int) -> list[int]:
        if self._profiles is None or pool_k <= 0:
            return []
        from . import _core

        scored: list[tuple[int, float]] = []
        left = self._profiles[frag_idx]
        for cand in range(n):
            if cand == frag_idx:
                continue
            score = float(_core.profile_complementary_score(left, self._profiles[cand]))
            scored.append((cand, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [cand for cand, _ in scored[:pool_k]]

    def candidate_pairs(self, *, k: int) -> set[tuple[int, int]]:
        if self._descriptors is None:
            raise RuntimeError("index has not been fitted")
        n = len(self._descriptors)
        retain_k = adaptive_candidates_per_fragment(n, k)
        probe_k = min(n - 1, max(retain_k * 2, retain_k + 4))
        profile_union_k = 0
        if self._profiles is not None and n >= 20:
            profile_union_k = min(n - 1, max(8, int(n**0.5 * 1.2)))
        pair_scores: dict[tuple[int, int], float] = {}
        for frag_idx in range(n):
            coarse: dict[int, float] = {}
            for side in range(N_SIDES):
                opposite = OPPOSITE_SIDES[side]
                query_vec = self._descriptors[frag_idx, self._side_slice(side)]
                for cand in self._side_indices[opposite].query_vector(
                    query_vec,
                    exclude=frag_idx,
                    k=probe_k,
                ):
                    score = self.complementary_score(frag_idx, cand)
                    coarse[cand] = max(coarse.get(cand, -1.0), score)
            ranked = sorted(coarse, key=coarse.get, reverse=True)[:retain_k]
            retained: set[int] = set(ranked)
            for cand in self._profile_top_candidates(frag_idx, n=n, pool_k=profile_union_k):
                retained.add(cand)
            for cand in retained:
                score = coarse.get(cand)
                if score is None:
                    score = self.complementary_score(frag_idx, cand)
                pair_scores[(min(frag_idx, cand), max(frag_idx, cand))] = score
        return set(pair_scores)
