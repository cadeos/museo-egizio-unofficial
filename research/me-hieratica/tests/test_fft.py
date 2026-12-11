import numpy as np

from hieratica.fft import fft_distance, fft_pass_mask, query_fft_spectrum


def test_fft_matches_tabin_rowwise() -> None:
    """Tabin uses np.fft.fft per row, not fft2."""
    flat = np.array([0.0, 255.0] * 2, dtype=np.float32)
    tabin = np.fft.fft(np.split(flat, 2))
    ours_r, ours_i = query_fft_spectrum(flat, size=2)
    assert np.allclose(tabin.real, ours_r)
    assert np.allclose(tabin.imag, ours_i)


def test_fft_identical_zero_distance() -> None:
    flat = np.array([0.0, 255.0, 0.0, 255.0], dtype=np.float32)
    assert fft_distance(flat, flat, size=2) == 0.0


def test_fft_pass_mask_threshold() -> None:
    q = np.zeros(4, dtype=np.float32)
    c = np.ones(4, dtype=np.float32) * 255.0
    mask = fft_pass_mask(q, np.stack([q, c]), threshold=1e9, size=2)
    assert mask.tolist() == [True, True]
