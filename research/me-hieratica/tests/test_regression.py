"""Regression tests on real Tabin data (skipped if data/ not present)."""

from pathlib import Path

import pytest

from hieratica.benchmark import evaluate_leave_one_out
from hieratica.data import load_tabin_dataset
from hieratica.matcher import MatcherMode

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
STATS_DIR = DATA_ROOT / "tabin-stats"

# Golden metrics from validated run (500 LOO, seed 42). Tolerance ±1.0 pp.
GOLDEN = {
    "ssd_baseline": {"prediction_top1": 68.8, "retrieval_top10": 85.4},
    "hieratica": {"prediction_top1": 76.0, "retrieval_top10": 88.0},
}


@pytest.fixture(scope="module")
def tabin_dataset():
    if not (STATS_DIR / "datasetstats.csv").exists():
        pytest.skip("Tabin stats not downloaded (run me-hieratica fetch-data)")
    return load_tabin_dataset(STATS_DIR)


@pytest.mark.parametrize(
    "mode,key",
    [
        (MatcherMode.SSD_BASELINE, "ssd_baseline"),
        (MatcherMode.PLUS, "hieratica"),
    ],
)
def test_no_regression_500_loo(tabin_dataset, mode, key):
    metrics = evaluate_leave_one_out(
        tabin_dataset, mode=mode, sample_size=500, seed=42
    )
    golden = GOLDEN[key]
    assert metrics.prediction_top1 >= golden["prediction_top1"] - 1.0
    assert metrics.retrieval_top10 >= golden["retrieval_top10"] - 1.5


def test_plus_beats_ssd(tabin_dataset):
    ssd = evaluate_leave_one_out(
        tabin_dataset, mode=MatcherMode.SSD_BASELINE, sample_size=500, seed=42
    )
    plus = evaluate_leave_one_out(
        tabin_dataset, mode=MatcherMode.PLUS, sample_size=500, seed=42
    )
    assert plus.prediction_top1 > ssd.prediction_top1
