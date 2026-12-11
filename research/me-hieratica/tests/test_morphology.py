"""Unit tests for morphological helpers."""

import numpy as np

from hieratica.morphology import (
    chamfer_distance,
    topology_distance,
    topology_signature,
)


def test_chamfer_identical_grids():
    grid = np.zeros((20, 20), dtype=np.uint8)
    grid[5:8, 5:8] = 255
    assert chamfer_distance(grid, grid) == 0.0


def test_chamfer_shifted_grids():
    a = np.zeros((20, 20), dtype=np.uint8)
    b = np.zeros((20, 20), dtype=np.uint8)
    a[5, 5] = 255
    b[5, 6] = 255
    d = chamfer_distance(a, b)
    assert 0.0 < d < 10.0


def test_topology_signature_open_stroke():
    grid = np.zeros((20, 20), dtype=np.uint8)
    grid[10, 5:15] = 255
    ink, components, endpoints = topology_signature(grid)
    assert ink == 10
    assert components == 1
    assert endpoints == 2


def test_topology_distance_same_shape():
    grid = np.zeros((20, 20), dtype=np.uint8)
    grid[3:6, 3:6] = 255
    sig = topology_signature(grid)
    assert topology_distance(sig, sig) == 0.0
