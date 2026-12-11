from __future__ import annotations

import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

STATS_ZIP_URL = (
    "https://github.com/jtabin/PaPYrus/raw/main/"
    "Data%20Set%20and%20Metrics/Precalculated%20Data%20Set%20Stats.zip"
)


@dataclass(frozen=True)
class SignRecord:
    index: int
    image: str
    sign_code: str
    aspect_ratio: float
    text_id: int
    facsimile_maker: int
    provenance: int


def parse_image_name(image: str) -> tuple[int, int, int]:
    """Metadata is always the last three integers before the text id in Tabin filenames."""
    stem = Path(image).stem
    parts = stem.split("_")
    if len(parts) < 4:
        return 0, 0, 0
    try:
        text_id = int(parts[-1])
        provenance = int(parts[-2])
        maker = int(parts[-3])
        return maker, provenance, text_id
    except ValueError:
        return 0, 0, 0


def load_stats_csv(stats_dir: Path) -> list[SignRecord]:
    path = stats_dir / "datasetstats.csv"
    records: list[SignRecord] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            idx = int(row[""])
            image = row["Image"]
            maker, provenance, text_id = parse_image_name(image)
            records.append(
                SignRecord(
                    index=idx,
                    image=image,
                    sign_code=row["SignCode"],
                    aspect_ratio=float(row["AspectRatio"]),
                    text_id=text_id,
                    facsimile_maker=maker,
                    provenance=provenance,
                )
            )
    return records


def load_pixel_matrix(stats_dir: Path, size: int) -> np.ndarray:
    path = stats_dir / f"pxls_{size}.csv"
    expected = size * size
    pixels: list[list[float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            values = [float(v) for v in row[2 : 2 + expected]]
            if len(values) != expected:
                raise ValueError(
                    f"Row in pxls_{size}.csv has {len(values)} pixels, expected {expected}"
                )
            pixels.append(values)
    return np.asarray(pixels, dtype=np.float32)


def _pixels_to_binary_grids(flat_matrix: np.ndarray, size: int) -> np.ndarray:
    """(N, size*size) float32 -> (N, size, size) uint8."""
    binary = (flat_matrix > 127.5).astype(np.uint8) * 255
    return binary.reshape(flat_matrix.shape[0], size, size)


def _precompute_fft_banks(flat_matrix: np.ndarray, size: int = 20) -> tuple[np.ndarray, np.ndarray]:
    grids = flat_matrix.reshape(flat_matrix.shape[0], size, size)
    spectrum = np.fft.fft(grids, axis=2)
    return spectrum.real.astype(np.float32), spectrum.imag.astype(np.float32)


@dataclass
class TabinDataset:
    records: list[SignRecord]
    pixels: dict[int, np.ndarray]
    sign_codes: np.ndarray
    aspect_ratios: np.ndarray
    text_ids: np.ndarray
    binary_grids_20: np.ndarray
    fft_real_20: np.ndarray
    fft_imag_20: np.ndarray
    aspect_sorted_indices: np.ndarray
    aspect_sorted_ratios: np.ndarray
    binary_grids: dict[int, np.ndarray] | None = None

    @property
    def size(self) -> int:
        return len(self.records)

    def grids_at(self, size: int) -> np.ndarray:
        """Binary (N, size, size) uint8 grids for a given pixel scale."""
        if size == 20:
            return self.binary_grids_20
        if self.binary_grids is not None and size in self.binary_grids:
            return self.binary_grids[size]
        raise KeyError(f"No binary grids precomputed for scale {size}")

    def sign_code_counts(self) -> dict[str, int]:
        if hasattr(self, "_sign_code_counts_cache"):
            return self._sign_code_counts_cache
        codes, counts = np.unique(self.sign_codes, return_counts=True)
        self._sign_code_counts_cache = {
            str(c): int(n) for c, n in zip(codes, counts, strict=True)
        }
        return self._sign_code_counts_cache


def load_tabin_dataset(stats_dir: Path) -> TabinDataset:
    records = load_stats_csv(stats_dir)
    pixels = {
        16: load_pixel_matrix(stats_dir, 16),
        20: load_pixel_matrix(stats_dir, 20),
        25: load_pixel_matrix(stats_dir, 25),
    }
    for scale, matrix in pixels.items():
        if matrix.shape[0] != len(records):
            raise ValueError(
                f"pxls_{scale} rows ({matrix.shape[0]}) != stats rows ({len(records)})"
            )
    aspect_ratios = np.array([r.aspect_ratio for r in records], dtype=np.float32)
    aspect_order = np.argsort(aspect_ratios, kind="mergesort")
    fft_real, fft_imag = _precompute_fft_banks(pixels[20], 20)
    binary_grids = {
        scale: _pixels_to_binary_grids(pixels[scale], scale) for scale in (16, 20, 25)
    }
    dataset = TabinDataset(
        records=records,
        pixels=pixels,
        sign_codes=np.array([r.sign_code for r in records]),
        aspect_ratios=aspect_ratios,
        text_ids=np.array([r.text_id for r in records], dtype=np.int32),
        binary_grids_20=binary_grids[20],
        fft_real_20=fft_real,
        fft_imag_20=fft_imag,
        aspect_sorted_indices=aspect_order.astype(np.int32),
        aspect_sorted_ratios=aspect_ratios[aspect_order],
        binary_grids=binary_grids,
    )
    try:
        from .idm import warm_up

        warm_up()
    except Exception:  # pragma: no cover - optional numba
        pass
    return dataset


def ensure_stats_dir(data_root: Path) -> Path:
    stats_dir = data_root / "tabin-stats"
    marker = stats_dir / "datasetstats.csv"
    if marker.exists():
        return stats_dir

    data_root.mkdir(parents=True, exist_ok=True)
    archive = data_root / "precalculated-stats.zip"
    if not archive.exists():
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            response = client.get(STATS_ZIP_URL)
            response.raise_for_status()
            archive.write_bytes(response.content)

    with zipfile.ZipFile(archive) as zf:
        prefix = "Precalculated Data Set Stats/"
        for member in zf.namelist():
            if member.startswith(prefix) and not member.endswith("/"):
                target = stats_dir / Path(member).name
                target.write_bytes(zf.read(member))
    if not marker.exists():
        raise FileNotFoundError(f"Missing datasetstats.csv in {stats_dir}")
    return stats_dir


OCR_ZIP_URL = (
    "https://github.com/jtabin/PaPYrus/raw/main/"
    "Data%20Set%20and%20Metrics/Precalculated%20OCR%20Results.zip"
)


def _ensure_ocr_zip(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    archive = data_root / "precalculated-ocr.zip"
    if not archive.exists():
        with httpx.Client(follow_redirects=True, timeout=300.0) as client:
            response = client.get(OCR_ZIP_URL)
            response.raise_for_status()
            archive.write_bytes(response.content)
    return archive


def _extract_ocr_member(data_root: Path, member: str, target: Path) -> Path:
    if target.exists():
        return target
    archive = _ensure_ocr_zip(data_root)
    with zipfile.ZipFile(archive) as zf:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(member))
    return target


def ensure_tabin_rand_samp_nameresults(data_root: Path) -> Path:
    return _extract_ocr_member(
        data_root,
        "Precalculated OCR Results/rand_samp2_nameresults.csv",
        data_root / "tabin-ocr" / "rand_samp2_nameresults.csv",
    )


def ensure_tabin_rand_samp_fullresults(data_root: Path) -> Path:
    return _extract_ocr_member(
        data_root,
        "Precalculated OCR Results/rand_samp2_fullresults.csv",
        data_root / "tabin-ocr" / "rand_samp2_fullresults.csv",
    )
