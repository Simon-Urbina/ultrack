import numpy as np

from ultimate_cv.calibration.homography import compute_homography, from_json, project_points, to_json


def test_corners_map_to_field():
    px = np.array([[100, 200], [1800, 210], [1900, 1000], [50, 980]], dtype=np.float32)
    h = compute_homography(px)
    out = project_points(h, px)
    assert np.allclose(out, [[0, 0], [100, 0], [100, 37], [0, 37]], atol=1e-3)


def test_json_roundtrip():
    h = np.eye(3)
    assert np.allclose(from_json(to_json(h)), h)
