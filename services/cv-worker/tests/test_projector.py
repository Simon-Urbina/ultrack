import json

import numpy as np
import pytest

from ultimate_cv.calibration.homography import near_field, project_points
from ultimate_cv.calibration.projector import FieldProjector


def test_moving_camera_uses_each_frame_and_skips_unknown_maps(tmp_path):
    video = tmp_path / "v.mp4"
    with pytest.raises(FileNotFoundError):
        FieldProjector.load(video)

    shift = np.array([[1.0, 0, 5], [0, 1, 0], [0, 0, 1]])
    np.savez(tmp_path / "v.camara.npz", map_ids=[0, 0, 1, -1], to_map=[np.eye(3), shift, np.eye(3), np.full((3, 3), np.nan)],
             cuts=[False, False, True, False])
    corners = [{"frame": 0, "px": [x * 10, y * 10], "m": [x, y]} for x in (0, 100) for y in (0, 37)]
    # la matriz guardada es de un seguimiento anterior: no debe usarse
    field = {"mapas": {"7": {"marcas": corners, "h": np.eye(3).tolist()}, "1": {"marcas": [], "h": None}}}
    (tmp_path / "v.campo.json").write_text(json.dumps(field))

    p = FieldProjector.load(video)
    assert np.allclose(p.at(0) @ [10, 10, 1], [1, 1, 1])
    assert np.allclose(p.at(1) @ [10, 10, 1], [1.5, 1, 1])
    assert p.at(2) is None and p.at(3) is None and p.at(99) is None
    assert [p.is_cut(i) for i in (0, 2, 99)] == [False, True, False]


def test_ufa_field_is_bigger(tmp_path):
    video = tmp_path / "v.mp4"
    np.savez(tmp_path / "v.camara.npz", map_ids=np.zeros(1, int), to_map=np.eye(3)[None], cuts=np.zeros(1, bool))
    corners = [{"frame": 0, "px": [x * 10, y * 10], "m": [x, y]} for x in (0, 109.73) for y in (0, 48.77)]
    (tmp_path / "v.campo.json").write_text(json.dumps({"cancha": "ufa", "mapas": {"0": {"marcas": corners, "h": None}}}))
    p = FieldProjector.load(video)
    assert p.size.width == 48.77
    at = project_points(p.at(0), np.array([[1050, 470], [1150, 470]]))
    assert near_field(at, 0.0, p.size).tolist() == [True, False]
    assert near_field(at, 0.0).tolist() == [False, False]  # fuera de una cancha normal
