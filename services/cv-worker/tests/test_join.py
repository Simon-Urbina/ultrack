import cv2
import numpy as np
import torch

from ultimate_cv.calibration.join import fill, fit_views, locate, match

SIZE = np.array([1920, 1080])


def _ray(pan_deg: float, focal: float, width: int = 960) -> np.ndarray:
    """Píxel (respecto al centro) -> dirección."""
    return cv2.Rodrigues(np.radians([-8.0, pan_deg, 0.4]))[0] @ np.diag([1 / focal, 1 / focal, 1.0])


def _view(ray: np.ndarray, world: np.ndarray, look: np.ndarray, rng) -> tuple:
    q = world @ np.linalg.inv(ray).T
    px = q[:, :2] / q[:, 2:]
    seen = (q[:, 2] > 0) & (np.abs(px[:, 0]) < 480) & (np.abs(px[:, 1]) < 270)
    return (px[seen] + rng.normal(0, 0.3, (seen.sum(), 2))).astype(np.float32), look[seen]


def _scene(seed: int):
    rng = np.random.default_rng(seed)
    yaw, pitch = np.radians(rng.uniform(-90, 90, 6000)), np.radians(rng.uniform(-30, 30, 6000))
    world = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], axis=1)
    return world, torch.nn.functional.normalize(torch.tensor(rng.normal(size=(6000, 64)), dtype=torch.float32), dim=1), rng


def test_views_of_one_camera_are_joined_and_another_camera_is_left_out():
    world, look, rng = _scene(0)
    other, other_look, _ = _scene(1)
    cams = [_ray(p, 900 + 20 * i) for i, p in enumerate(np.linspace(-50, 50, 12))]
    views = [_view(c, world, look, rng) for c in cams] + [_view(c, other, other_look, rng) for c in cams[:3]]
    joined = fit_views(views)
    assert sorted(joined) == list(range(12))

    target = _ray(13.0, 1000)
    matches = [(*m, joined[i]) for i in joined if (m := match(_view(target, world, look, rng), views[i])) is not None]
    to_first = np.linalg.inv(joined[0]) @ locate(matches)
    real = np.linalg.inv(cams[0]) @ target
    for px in ([0, 0, 1.0], [300, 150, 1.0]):
        a, b = to_first @ px, real @ px
        assert np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))) < 0.1


def test_jumps_of_the_tracking_do_not_reach_the_filled_frames():
    shift = np.array([[1, 0, -960], [0, 1, -540], [0, 0, 1.0]])
    real = [_ray(0.05 * k, 1800) @ shift for k in range(91)]
    tracked = np.stack([np.linalg.inv(real[0]) @ r for r in real])
    tracked[40:] = np.array([[1, 0, 25.0], [0, 1, 8], [0, 0, 1]]) @ tracked[40:]  # corrección de golpe
    rays, gaps = fill([(0, 91)], {0: real[0], 90: real[90]}, tracked, SIZE)
    assert gaps[0] < 1
    for k in (20, 39, 40, 41, 70):
        q = np.linalg.inv(real[k]) @ rays[k] @ [960, 540, 1]
        assert np.linalg.norm(q[:2] / q[2] - [960, 540]) < 1


def test_segment_that_does_not_reach_the_next_anchor_is_dropped():
    shift = np.array([[1, 0, -960], [0, 1, -540], [0, 0, 1.0]])
    tracked = np.tile(np.eye(3), (31, 1, 1))
    rays, _ = fill([(0, 31)], {0: _ray(0, 1800) @ shift, 30: _ray(20, 1800) @ shift}, tracked, SIZE)
    assert np.isnan(rays[15]).all() and not np.isnan(rays[30]).any()
