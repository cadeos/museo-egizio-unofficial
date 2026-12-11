from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..models import SyntheticSample


@dataclass(frozen=True)
class PoolFragment:
    """One fragment in the global evaluation pool."""

    global_id: int
    sample_id: str
    source_catalog_id: str
    local_id: int
    path: Path
    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area_px: int


@dataclass(frozen=True)
class LabeledJoin:
    """Ground-truth join edge between two pool fragments."""

    sample_id: str
    source_catalog_id: str
    a_global: int
    b_global: int
    offset_a_to_b: tuple[float, float]


def load_synthetic_samples(synthetic_root: Path) -> list[SyntheticSample]:
    samples: list[SyntheticSample] = []
    for gt_path in sorted(synthetic_root.glob("*/ground_truth.json")):
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        samples.append(SyntheticSample.model_validate(payload))
    return samples


def build_global_pool(
    samples: list[SyntheticSample],
    *,
    data_root: Path,
) -> tuple[list[PoolFragment], list[LabeledJoin]]:
    fragments: list[PoolFragment] = []
    joins: list[LabeledJoin] = []
    local_to_global: dict[tuple[str, int], int] = {}

    for sample in samples:
        sample_dir = data_root / "synthetic" / sample.synthetic_id
        for record in sample.fragments:
            gid = len(fragments)
            local_to_global[(sample.synthetic_id, record.id)] = gid
            frag_path = sample_dir / "fragments" / record.file
            img = cv2.imread(str(frag_path), cv2.IMREAD_UNCHANGED)
            area = int((img[:, :, 3] > 0).sum()) if img is not None and img.ndim == 3 else 0
            fragments.append(
                PoolFragment(
                    global_id=gid,
                    sample_id=sample.synthetic_id,
                    source_catalog_id=sample.source_catalog_id,
                    local_id=record.id,
                    path=frag_path,
                    centroid=record.centroid,
                    bbox=record.bbox,
                    area_px=area,
                )
            )

        for join in sample.joins:
            a_global = local_to_global[(sample.synthetic_id, join.a)]
            b_global = local_to_global[(sample.synthetic_id, join.b)]
            joins.append(
                LabeledJoin(
                    sample_id=sample.synthetic_id,
                    source_catalog_id=sample.source_catalog_id,
                    a_global=a_global,
                    b_global=b_global,
                    offset_a_to_b=join.offset_a_to_b,
                )
            )
    return fragments, joins


def load_fragment_rgba(fragment: PoolFragment) -> np.ndarray:
    img = cv2.imread(str(fragment.path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(fragment.path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def contour_from_alpha(rgba: np.ndarray, *, pad: int = 8) -> np.ndarray:
    alpha = (rgba[:, :, 3] > 0).astype(np.uint8) * 255
    if alpha.sum() == 0:
        return np.empty((0, 2), dtype=np.float32)
    padded = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    padded = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    contour -= np.float32([pad, pad])
    return contour
