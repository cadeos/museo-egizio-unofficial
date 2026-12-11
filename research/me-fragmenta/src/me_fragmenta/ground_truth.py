from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import JoinRecord, SyntheticSample
from .synth import _joins_from_exported_fragments


def contact_radius_for_sample(sample: SyntheticSample) -> int:
    """Match the dilation radius used during synthetic export."""
    nested = sample.params.get("params", {})
    gap_px = int(nested.get("gap_px", 2))
    edge_amplitude = sample.params.get("edge_roughening_px")
    if edge_amplitude is None:
        edge_amplitude = float(nested.get("edge_noise_px", 1.5))
    return int(np.ceil(gap_px + 2.0 * float(edge_amplitude) + 2.0))


def recompute_joins(sample: SyntheticSample, sample_dir: Path) -> list[JoinRecord]:
    """Detect adjacencies from exported fragment alpha masks."""
    fragments: list[np.ndarray] = []
    bboxes: list[tuple[int, int, int, int]] = []
    for record in sample.fragments:
        path = sample_dir / "fragments" / record.file
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        fragments.append(image)
        bboxes.append(record.bbox)
    return _joins_from_exported_fragments(
        fragments,
        bboxes,
        contact_radius_px=contact_radius_for_sample(sample),
    )


@dataclass(frozen=True)
class GroundTruthUpdate:
    synthetic_id: str
    fragments: int
    old_joins: int
    new_joins: int


def fix_sample_ground_truth(sample_dir: Path) -> GroundTruthUpdate:
    gt_path = sample_dir / "ground_truth.json"
    sample = SyntheticSample.model_validate(
        json.loads(gt_path.read_text(encoding="utf-8"))
    )
    old_count = len(sample.joins)
    joins = recompute_joins(sample, sample_dir)
    sample.joins = joins
    sample.params["n_joins"] = len(joins)
    sample.params["join_method"] = "exported-mask adjacency"
    gt_path.write_text(
        json.dumps(sample.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return GroundTruthUpdate(
        synthetic_id=sample.synthetic_id,
        fragments=len(sample.fragments),
        old_joins=old_count,
        new_joins=len(joins),
    )


def fix_all_ground_truths(synthetic_root: Path) -> list[GroundTruthUpdate]:
    updates: list[GroundTruthUpdate] = []
    for gt_path in sorted(synthetic_root.glob("*/ground_truth.json")):
        updates.append(fix_sample_ground_truth(gt_path.parent))
    return updates
