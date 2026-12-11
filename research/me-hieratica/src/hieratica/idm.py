from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    njit = None
    prange = range

SIZE = 20
CONTEXT = 2
WARP = 4


if njit is not None:

    @njit(cache=True)
    def _flat_to_binary_grid(flat: np.ndarray, size: int) -> np.ndarray:
        grid = np.empty((size, size), dtype=np.uint8)
        for i in range(size * size):
            grid[i // size, i % size] = 255 if flat[i] > 127.5 else 0
        return grid

    @njit(cache=True)
    def _idm_distance_grid(
        im1: np.ndarray, im2: np.ndarray, size: int, context: int, warp: int
    ) -> float:
        max_cost = (2 * context + 1) * (2 * context + 1)
        total = 0.0
        for x1 in range(size):
            for y1 in range(size):
                best = max_cost
                for x2 in range(x1 - warp, x1 + warp + 1):
                    if x2 < 0 or x2 >= size:
                        continue
                    for y2 in range(y1 - warp, y1 + warp + 1):
                        if y2 < 0 or y2 >= size:
                            continue
                        cost = 0
                        for xd in range(-context, context + 1):
                            for yd in range(-context, context + 1):
                                xa, ya = x1 + xd, y1 + yd
                                xb, yb = x2 + xd, y2 + yd
                                a = (
                                    255
                                    if xa < 0 or xa >= size or ya < 0 or ya >= size
                                    else im1[ya, xa]
                                )
                                b = (
                                    255
                                    if xb < 0 or xb >= size or yb < 0 or yb >= size
                                    else im2[yb, xb]
                                )
                                if a != b:
                                    cost += 1
                        if cost < best:
                            best = cost
                total += best
        return total

    @njit(cache=True, parallel=True)
    def _idm_scores_grids_impl(
        query: np.ndarray,
        candidates: np.ndarray,
        size: int,
        context: int,
        warp: int,
    ) -> np.ndarray:
        n = candidates.shape[0]
        scores = np.empty(n, dtype=np.float64)
        for i in prange(n):
            scores[i] = _idm_distance_grid(query, candidates[i], size, context, warp)
        return scores

    @njit(cache=True)
    def _idm_scores_flat_impl(
        query_flat: np.ndarray, candidate_flats: np.ndarray, size: int
    ) -> np.ndarray:
        query = _flat_to_binary_grid(query_flat, size)
        n = candidate_flats.shape[0]
        scores = np.empty(n, dtype=np.float64)
        for i in range(n):
            cand = _flat_to_binary_grid(candidate_flats[i], size)
            scores[i] = _idm_distance_grid(query, cand, size, CONTEXT, WARP)
        return scores

    @njit(cache=True)
    def _idm_scores_grids_serial(
        query: np.ndarray,
        candidates: np.ndarray,
        size: int,
        context: int,
        warp: int,
    ) -> np.ndarray:
        n = candidates.shape[0]
        scores = np.empty(n, dtype=np.float64)
        for i in range(n):
            scores[i] = _idm_distance_grid(query, candidates[i], size, context, warp)
        return scores

    def idm_scores_grids(
        query_grid: np.ndarray,
        candidate_grids: np.ndarray,
        *,
        size: int = SIZE,
        context: int = CONTEXT,
        warp: int = WARP,
    ) -> np.ndarray:
        n = candidate_grids.shape[0]
        if n >= 128:
            return _idm_scores_grids_impl(
                query_grid, candidate_grids, size, context, warp
            )
        return _idm_scores_grids_serial(
            query_grid, candidate_grids, size, context, warp
        )

    def idm_scores(
        query_flat: np.ndarray,
        candidate_flats: np.ndarray,
        size: int = SIZE,
    ) -> np.ndarray:
        return _idm_scores_flat_impl(query_flat, candidate_flats, size)

    def warm_up() -> None:
        q = np.zeros(SIZE * SIZE, dtype=np.float32)
        c = np.zeros((2, SIZE * SIZE), dtype=np.float32)
        idm_scores(q, c)
        g = np.zeros((2, SIZE, SIZE), dtype=np.uint8)
        idm_scores_grids(_flat_to_binary_grid(q, SIZE), g)

else:  # pragma: no cover

    def idm_scores_grids(
        query_grid: np.ndarray,
        candidate_grids: np.ndarray,
        *,
        size: int = SIZE,
        context: int = CONTEXT,
        warp: int = WARP,
    ) -> np.ndarray:
        raise RuntimeError("numba is required for PaPYrus IDM mode (pip install numba)")

    def idm_scores(
        query_flat: np.ndarray,
        candidate_flats: np.ndarray,
        size: int = SIZE,
    ) -> np.ndarray:
        raise RuntimeError("numba is required for PaPYrus IDM mode (pip install numba)")

    def warm_up() -> None:
        return None


def warp_for_size(size: int) -> int:
    """Deformation window scaled to grid resolution (WARP=4 at SIZE=20)."""
    return max(1, int(round(WARP * size / SIZE)))


def multiscale_idm_pseudo_scores(
    dataset,
    query_index: int,
    candidate_indices: np.ndarray,
    scales: tuple[int, ...],
    *,
    rrf_k: float = 40.0,
) -> np.ndarray:
    """Fused IDM distance over multiple grid resolutions (lower = better).

    Single-scale ``(20,)`` returns raw grid-20 IDM distances (backward compatible).
    Multi-scale fuses per-scale IDM rankings via reciprocal-rank fusion and
    returns a negative-RRF pseudo-score so that ``argsort`` keeps best first.
    """
    if candidate_indices.size == 0:
        return np.empty(0, dtype=np.float64)
    if len(scales) == 1 and scales[0] == SIZE:
        grids = dataset.grids_at(SIZE)
        return idm_scores_grids(grids[query_index], grids[candidate_indices])

    n = candidate_indices.size
    fused = np.zeros(n, dtype=np.float64)
    for scale in scales:
        grids = dataset.grids_at(scale)
        scores = idm_scores_grids(
            grids[query_index],
            grids[candidate_indices],
            size=scale,
            context=CONTEXT,
            warp=warp_for_size(scale),
        )
        order = np.argsort(scores)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        fused += 1.0 / (rrf_k + ranks + 1.0)
    return -fused
