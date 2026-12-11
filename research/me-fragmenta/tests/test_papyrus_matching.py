from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from me_fragmenta.benchmark.papyrus_matching import (
    DEFAULT_PM_SAMPLE,
    evaluate_intra_document,
    export_for_papyrus_matching,
    score_pair_from_h5,
    smallest_synthetic_sample,
)
from me_fragmenta.benchmark.dataset import load_synthetic_samples
from me_fragmenta.models import FragmentRecord, JoinRecord, SyntheticSample, SourceKind


def test_smallest_sample_is_tpop_17(data_root: Path) -> None:
    samples = load_synthetic_samples(data_root / "synthetic")
    smallest = smallest_synthetic_sample(samples)
    assert smallest.synthetic_id == DEFAULT_PM_SAMPLE
    assert len(smallest.fragments) == 8


def test_evaluate_intra_document_scores(tmp_path: Path) -> None:
    sample = SyntheticSample(
        synthetic_id="demo_L2",
        source_catalog_id="demo.unknown",
        source=SourceKind.TPOP_OPEN,
        difficulty="L2",
        source_image="source.png",
        fragments=[
            FragmentRecord(id=0, file="frag_00.png", centroid=(0, 0), bbox=(0, 0, 1, 1), polygon=[]),
            FragmentRecord(id=1, file="frag_01.png", centroid=(1, 0), bbox=(1, 0, 2, 1), polygon=[]),
        ],
        joins=[JoinRecord(a=0, b=1, offset_a_to_b=(1.0, 0.0))],
    )
    pair_scores = {(0, 1): 0.95, (1, 0): 0.95}
    metrics = evaluate_intra_document(sample, pair_scores)
    assert metrics.queries == 2
    assert metrics.hits_at_1 == 2


def test_export_fragments(data_root: Path, tmp_path: Path) -> None:
    samples = load_synthetic_samples(data_root / "synthetic")
    sample = next(s for s in samples if s.synthetic_id == DEFAULT_PM_SAMPLE)
    export_dir = tmp_path / "export"
    export_for_papyrus_matching(
        sample,
        synthetic_root=data_root / "synthetic",
        export_dir=export_dir,
    )
    assert len(list(export_dir.glob("*.png"))) == len(sample.fragments)


def test_score_pair_from_h5(tmp_path: Path) -> None:
    h5_path = tmp_path / "frag_00__frag_01.hdf5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("scores", data=np.array([0.2, 0.8], dtype=np.float32))
    assert score_pair_from_h5(h5_path) == 0.5
