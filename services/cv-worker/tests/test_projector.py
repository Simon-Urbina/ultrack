import json

import numpy as np
import pytest

from ultimate_cv.calibration.projector import FieldProjector


def test_moving_camera_uses_each_frame_and_skips_unknown_maps(tmp_path):
    video = tmp_path / "v.mp4"
    with pytest.raises(FileNotFoundError):
        FieldProjector.load(video)

    shift = np.array([[1.0, 0, 5], [0, 1, 0], [0, 0, 1]])
    np.savez(tmp_path / "v.camara.npz", map_ids=[0, 0, 1, -1], to_map=[np.eye(3), shift, np.eye(3), np.full((3, 3), np.nan)])
    field = {"mapas": {"0": {"marcas": [], "h": (np.diag([0.1, 0.1, 1])).tolist()}, "1": {"marcas": [], "h": None}}}
    (tmp_path / "v.campo.json").write_text(json.dumps(field))

    p = FieldProjector.load(video)
    assert np.allclose(p.at(0) @ [10, 10, 1], [1, 1, 1])
    assert np.allclose(p.at(1) @ [10, 10, 1], [1.5, 1, 1])
    assert p.at(2) is None and p.at(3) is None and p.at(99) is None
