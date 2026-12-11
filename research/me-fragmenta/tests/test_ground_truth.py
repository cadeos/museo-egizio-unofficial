from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from me_fragmenta.ground_truth import (
    contact_radius_for_sample,
    fix_sample_ground_truth,
    recompute_joins,
)
from me_fragmenta.models import FragmentRecord, JoinRecord, SyntheticSample, SourceKind


def _write_sample(sample_dir: Path, sample: SyntheticSample) -> None:
    (sample_dir / "ground_truth.json").write_text(
        json.dumps(sample.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def test_contact_radius_uses_export_roughening() -> None:
    sample = SyntheticSample(
        synthetic_id="demo_L2",
        source_catalog_id="demo",
        source=SourceKind.TPOP_OPEN,
        difficulty="L2",
        source_image="synthetic/demo_L2/source_prepared.png",
        fragments=[],
        joins=[],
        params={
            "params": {"gap_px": 2, "edge_noise_px": 1.5},
            "edge_roughening_px": 35.0,
        },
    )
    assert contact_radius_for_sample(sample) == 74


def test_recompute_joins_from_exported_masks(tmp_path: Path) -> None:
    sample_dir = tmp_path / "demo_L2"
    frag_dir = sample_dir / "fragments"
    frag_dir.mkdir(parents=True)

    left = np.zeros((40, 20, 4), dtype=np.uint8)
    right = np.zeros((40, 20, 4), dtype=np.uint8)
    left[:, :, 3] = 255
    right[:, :, 3] = 255
    cv2.imwrite(str(frag_dir / "frag_00.png"), left)
    cv2.imwrite(str(frag_dir / "frag_01.png"), right)

    sample = SyntheticSample(
        synthetic_id="demo_L2",
        source_catalog_id="demo",
        source=SourceKind.TPOP_OPEN,
        difficulty="L2",
        source_image="synthetic/demo_L2/source_prepared.png",
        fragments=[
            FragmentRecord(
                id=0,
                file="frag_00.png",
                centroid=(10.0, 20.0),
                bbox=(0, 0, 20, 40),
                polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 40.0), (0.0, 40.0)],
            ),
            FragmentRecord(
                id=1,
                file="frag_01.png",
                centroid=(34.0, 20.0),
                bbox=(24, 0, 44, 40),
                polygon=[(24.0, 0.0), (44.0, 0.0), (44.0, 40.0), (24.0, 40.0)],
            ),
        ],
        joins=[],
        params={"params": {"gap_px": 2, "edge_noise_px": 1.5}, "edge_roughening_px": 5.0},
    )
    _write_sample(sample_dir, sample)

    joins = recompute_joins(sample, sample_dir)
    assert [(join.a, join.b) for join in joins] == [(0, 1)]

    update = fix_sample_ground_truth(sample_dir)
    assert update.old_joins == 0
    assert update.new_joins == 1
    payload = json.loads((sample_dir / "ground_truth.json").read_text(encoding="utf-8"))
    assert payload["params"]["join_method"] == "exported-mask adjacency"
