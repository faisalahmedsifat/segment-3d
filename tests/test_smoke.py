"""Smoke tests for Segment3D core geometry, spatial indexing, and sample assets."""

from pathlib import Path
import sys

import numpy as np
from stl import mesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from optimized_segmentation import OptimizedSegmentation  # noqa: E402


def test_sample_stl_is_readable() -> None:
    """Verify the bundled sample STL mesh loads with valid geometry."""
    sample_path = ROOT / "data" / "test_model.stl"
    assert sample_path.is_file(), "Expected bundled sample mesh at data/test_model.stl"

    loaded = mesh.Mesh.from_file(str(sample_path))
    assert len(loaded.vectors) > 0


def test_kdtree_spatial_index_query() -> None:
    """Verify KD-tree spatial index builds and returns expected nearest neighbors."""
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [10.0, 10.0, 10.0],
        ],
        dtype=np.float64,
    )
    seg = OptimizedSegmentation(renderer=None, vtk_widget=None)
    seg.build_spatial_index(points)

    assert seg.kdtree is not None
    indices = seg.find_nearby_points_vectorized(np.array([[0.05, 0.0, 0.0]]), radius=0.5)
    assert set(indices) == {0, 1}
