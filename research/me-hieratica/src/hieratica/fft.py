"""PaPYrus FFT pre-filter (Tabin notebook constants)."""

from __future__ import annotations

import numpy as np

SIZE = 20
C = SIZE
D = 3
G = 1100
DEFAULT_FFT_THRESHOLD = 9_500_000.0

_WEIGHTS: dict[int, np.ndarray] = {}


def _weight_matrix(size: int = SIZE, c: int = C, d: int = D, g: int = G) -> np.ndarray:
    cached = _WEIGHTS.get(size)
    if cached is not None:
        return cached
    w = np.zeros((size, size), dtype=np.float64)
    for x in range(size):
        for y in range(size):
            if x >= c or y >= c:
                continue
            if y == 0 and x in (5, 10, 11, 12):
                w[x, y] = float(g)
            else:
                w[x, y] = float(d + (c - x) + (c - y))
    _WEIGHTS[size] = w
    return w


def _flat_to_grid(flat: np.ndarray, size: int) -> np.ndarray:
    return flat.reshape(size, size)


def _row_fft(grid: np.ndarray) -> np.ndarray:
    """Tabin applies ``np.fft.fft`` to each image row (not ``fft2``)."""
    if grid.ndim == 2:
        return np.fft.fft(grid, axis=1)
    return np.fft.fft(grid, axis=2)


def fft_spectrum(flat: np.ndarray, *, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    spectrum = _row_fft(_flat_to_grid(flat, size))
    return spectrum.real, spectrum.imag


def fft_distance(
    query_flat: np.ndarray,
    candidate_flat: np.ndarray,
    *,
    size: int = SIZE,
    weights: np.ndarray | None = None,
) -> float:
    w = weights if weights is not None else _weight_matrix(size)
    q_fft = _row_fft(_flat_to_grid(query_flat, size))
    c_fft = _row_fft(_flat_to_grid(candidate_flat, size))
    return float(
        np.sum(np.abs(q_fft.real - c_fft.real) * w)
        + np.sum(np.abs(q_fft.imag - c_fft.imag) * w)
    )


def fft_distances(
    query_flat: np.ndarray,
    candidate_flats: np.ndarray,
    *,
    size: int = SIZE,
) -> np.ndarray:
    if candidate_flats.size == 0:
        return np.empty(0, dtype=np.float64)
    w = _weight_matrix(size)
    q_fft = _row_fft(_flat_to_grid(query_flat, size))
    q_real = q_fft.real
    q_imag = q_fft.imag

    grids = candidate_flats.reshape(candidate_flats.shape[0], size, size)
    c_fft = _row_fft(grids)
    real_diff = np.abs(c_fft.real - q_real[None, :, :]) * w[None, :, :]
    imag_diff = np.abs(c_fft.imag - q_imag[None, :, :]) * w[None, :, :]
    return np.sum(real_diff + imag_diff, axis=(1, 2))


def fft_distances_cached(
    query_real: np.ndarray,
    query_imag: np.ndarray,
    candidate_real: np.ndarray,
    candidate_imag: np.ndarray,
    *,
    size: int = SIZE,
) -> np.ndarray:
    """L1 weighted FFT distance using precomputed candidate spectra."""
    if candidate_real.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    w = _weight_matrix(size)
    real_diff = np.abs(candidate_real - query_real[None, :, :]) * w[None, :, :]
    imag_diff = np.abs(candidate_imag - query_imag[None, :, :]) * w[None, :, :]
    return np.sum(real_diff + imag_diff, axis=(1, 2))


def query_fft_spectrum(flat: np.ndarray, *, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    spectrum = _row_fft(_flat_to_grid(flat, size))
    return spectrum.real, spectrum.imag


def fft_pass_mask(
    query_flat: np.ndarray,
    candidate_flats: np.ndarray,
    *,
    threshold: float = DEFAULT_FFT_THRESHOLD,
    size: int = SIZE,
) -> np.ndarray:
    return fft_distances(query_flat, candidate_flats, size=size) < threshold


def fft_pass_mask_cached(
    query_real: np.ndarray,
    query_imag: np.ndarray,
    candidate_real: np.ndarray,
    candidate_imag: np.ndarray,
    *,
    threshold: float = DEFAULT_FFT_THRESHOLD,
    size: int = SIZE,
) -> np.ndarray:
    return (
        fft_distances_cached(
            query_real, query_imag, candidate_real, candidate_imag, size=size
        )
        < threshold
    )
