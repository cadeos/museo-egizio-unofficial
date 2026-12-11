"""Lightweight morphological scores for shortlist reranking (Chamfer, topology)."""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    njit = None


def _foreground_points(grid: np.ndarray) -> np.ndarray:
    """Return (n, 2) array of (row, col) for ink pixels."""
    pts = np.argwhere(grid > 127)
    return pts.astype(np.float64)


if njit is not None:

    @njit(cache=True)
    def _chamfer_symmetric(query_pts: np.ndarray, cand_pts: np.ndarray) -> float:
        if query_pts.shape[0] == 0 or cand_pts.shape[0] == 0:
            return 1e12
        total = 0.0
        for i in range(query_pts.shape[0]):
            best = 1e12
            qy, qx = query_pts[i, 0], query_pts[i, 1]
            for j in range(cand_pts.shape[0]):
                dy = qy - cand_pts[j, 0]
                dx = qx - cand_pts[j, 1]
                d = dy * dy + dx * dx
                if d < best:
                    best = d
            total += best
        for i in range(cand_pts.shape[0]):
            best = 1e12
            cy, cx = cand_pts[i, 0], cand_pts[i, 1]
            for j in range(query_pts.shape[0]):
                dy = cy - query_pts[j, 0]
                dx = cx - query_pts[j, 1]
                d = dy * dy + dx * dx
                if d < best:
                    best = d
            total += best
        return total / (query_pts.shape[0] + cand_pts.shape[0])

    def chamfer_distance(query_grid: np.ndarray, candidate_grid: np.ndarray) -> float:
        q_pts = _foreground_points(query_grid)
        c_pts = _foreground_points(candidate_grid)
        return float(_chamfer_symmetric(q_pts, c_pts))

else:

    def chamfer_distance(query_grid: np.ndarray, candidate_grid: np.ndarray) -> float:
        q_pts = _foreground_points(query_grid)
        c_pts = _foreground_points(candidate_grid)
        if q_pts.size == 0 or c_pts.size == 0:
            return 1e12
        diff = q_pts[:, None, :] - c_pts[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        q_to_c = float(np.mean(np.min(d2, axis=1)))
        c_to_q = float(np.mean(np.min(d2, axis=0)))
        return q_to_c + c_to_q


def chamfer_best_class(
    query_grid: np.ndarray,
    pool_indices: np.ndarray,
    candidate_grids: np.ndarray,
    sign_codes: np.ndarray,
    *,
    classes: tuple[str, ...] | None = None,
) -> str:
    """Pick Gardiner code with lowest mean Chamfer among pool instances."""
    codes = sign_codes[pool_indices]
    target_classes = classes if classes is not None else np.unique(codes)
    best_code = str(codes[0])
    best_score = np.inf
    for code in target_classes:
        code = str(code)
        mask = codes == code
        if not np.any(mask):
            continue
        idxs = np.flatnonzero(mask)
        scores = [
            chamfer_distance(query_grid, candidate_grids[i])
            for i in idxs
        ]
        class_score = float(np.min(scores))
        if class_score < best_score:
            best_score = class_score
            best_code = code
    return best_code


def topology_signature(grid: np.ndarray) -> tuple[int, int, int]:
    """Light topology: (ink_pixels, 4-neighbor components, endpoints)."""
    ink = grid > 127
    ink_count = int(np.sum(ink))
    if ink_count == 0:
        return 0, 0, 0
    h, w = ink.shape
    visited = np.zeros_like(ink, dtype=np.bool_)
    components = 0
    for r in range(h):
        for c in range(w):
            if not ink[r, c] or visited[r, c]:
                continue
            components += 1
            stack = [(r, c)]
            visited[r, c] = True
            while stack:
                y, x = stack.pop()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and ink[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    endpoints = 0
    for r in range(h):
        for c in range(w):
            if not ink[r, c]:
                continue
            neighbors = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = r + dy, c + dx
                if 0 <= ny < h and 0 <= nx < w and ink[ny, nx]:
                    neighbors += 1
            if neighbors <= 1:
                endpoints += 1
    return ink_count, components, endpoints


def topology_distance(sig_a: tuple[int, int, int], sig_b: tuple[int, int, int]) -> float:
    return float(
        abs(sig_a[0] - sig_b[0])
        + 3.0 * abs(sig_a[1] - sig_b[1])
        + 2.0 * abs(sig_a[2] - sig_b[2])
    )
