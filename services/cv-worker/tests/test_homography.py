import numpy as np
import pytest

from ultimate_cv.calibration.homography import compute_homography, fit_landmarks, from_json, near_field, project_points, to_json


def test_corners_map_to_field():
    px = np.array([[100, 200], [1800, 210], [1900, 1000], [50, 980]], dtype=np.float32)
    h = compute_homography(px)
    out = project_points(h, px)
    assert np.allclose(out, [[0, 0], [100, 0], [100, 37], [0, 37]], atol=1e-3)


def test_json_roundtrip():
    h = np.eye(3)
    assert np.allclose(from_json(to_json(h)), h)


def test_landmarks_mix_corners_and_line_points():
    h = compute_homography(np.array([[-900, 250], [2700, 260], [3900, 1400], [-1800, 1300]], dtype=np.float32))
    field = [(0, 0), (18, 0), (82, 0), (50, 37), (18, None), (82, None), (None, 37), (None, 37)]
    real = np.array([(0, 0), (18, 0), (82, 0), (50, 37), (18, 20), (82, 25), (30, 37), (70, 37)], dtype=float)
    px = project_points(np.linalg.inv(h), real)
    fitted = fit_landmarks(np.c_[px, np.ones(len(px))], field)
    inside = np.array([[10, 5], [50, 18], [95, 30]], dtype=float)
    assert np.allclose(project_points(fitted, project_points(np.linalg.inv(h), inside)), inside, atol=0.05)


def test_landmarks_rejects_insufficient_marks():
    on_one_line = [(x, 0) for x in (0, 18, 50, 82, 100)]
    with pytest.raises(ValueError):
        fit_landmarks(np.array([[x * 10, 200 + x, 1] for x, _ in on_one_line], dtype=float), on_one_line)


def test_near_field_discards_points_beyond_horizon():
    xy = np.array([[50, 18], [-10, 40], [50, -25], [40000, 10], [np.nan, 5], [-np.inf, 5]])
    assert near_field(xy, 20).tolist() == [True, True, False, False, False, False]
