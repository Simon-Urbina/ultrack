import cv2
import numpy as np

from ultimate_cv.calibration import refine
from ultimate_cv.calibration.camera import CameraTracker, _Key
from ultimate_cv.calibration.refine import key_corrections

W, H = 1920, 1080


def _camera(pan_deg: float, focal: float) -> np.ndarray:
    """Dirección en el mundo -> píxel a 960 de ancho."""
    r = cv2.Rodrigues(np.radians([6.0, pan_deg, 0.5]))[0]
    return np.array([[focal, 0, 480], [0, focal, 270], [0, 0, 1]]) @ r.T


def _error(refs, cams):
    """Peor desacuerdo, en píxeles, entre el primer y cada otro cuadro del que comparte vista."""
    worst = 0.0
    for a in range(len(cams)):
        for b in range(a + 1, min(a + 4, len(cams))):
            pts = np.float64([[[480, 270]], [[500, 400]]])
            real = cv2.perspectiveTransform(pts, cams[b] @ np.linalg.inv(cams[a]))
            est = cv2.perspectiveTransform(pts, np.linalg.inv(refs[b]) @ refs[a])
            worst = max(worst, np.abs(real - est).max())
    return worst


def _drifted_tracker():
    rng = np.random.default_rng(0)
    yaw, pitch = np.radians(rng.uniform(-90, 90, 6000)), np.radians(rng.uniform(-25, 25, 6000))
    world = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], axis=1)
    look = rng.normal(size=(6000, 64)).astype(np.float32)
    cams = [_camera(p, 900 + 25 * i) for i, p in enumerate(np.linspace(-50, 50, 12))]

    tracker, ref = CameraTracker(), np.eye(3)
    for i, cam in enumerate(cams):
        q = world @ cam.T
        px = q[:, :2] / q[:, 2:]
        seen = (q[:, 2] > 0) & (px[:, 0] > 0) & (px[:, 0] < 960) & (px[:, 1] > 0) & (px[:, 1] < 540)
        if i:  # cada eslabón añade un pequeño error, como en el seguimiento real
            ref = ref @ cams[i - 1] @ np.linalg.inv(cam) @ (np.eye(3) + rng.normal(0, [[3e-3] * 3, [3e-3] * 3, [1e-6, 1e-6, 0]]))
        noisy = (px[seen] + rng.normal(0, 0.3, (seen.sum(), 2))).astype(np.float32)
        tracker.keys.append(_Key(noisy, look[seen], ref / ref[2, 2], 0))

    return tracker, cams


def _corrected(tracker):
    scale = np.diag([960 / W, 960 / W, 1])
    return [scale @ c @ np.linalg.inv(scale) @ o for c, o in zip(key_corrections(tracker, (W, H)), [k.to_ref for k in tracker.keys])]


def test_global_fit_removes_accumulated_drift():
    tracker, cams = _drifted_tracker()
    assert _error([k.to_ref for k in tracker.keys], cams) > 3
    assert _error(_corrected(tracker), cams) < 0.5


def test_key_that_starts_far_away_does_not_stay_stuck(monkeypatch):
    tracker, cams = _drifted_tracker()
    real = refine._propagate

    def bad_start(n, pairs, known):
        x = real(n, pairs, known)
        if len(known) == 1:  # solo el primer arranque: el cuadro 6 mira hacia atrás y con otro zoom
            x[6] = [np.log(4000), 0, 3.0, 0]
        return x

    monkeypatch.setattr(refine, "_propagate", bad_start)
    assert _error(_corrected(tracker), cams) < 0.5


def test_a_runaway_focal_does_not_break_the_fit():
    from ultimate_cv.calibration.refine import _to_refs
    refs = _to_refs(np.array([[7.0, 0, 0, 0], [900.0, 0, 0.1, 0], [-900.0, 0, 0, 0.1]]), 0)
    assert all(np.isfinite(np.linalg.inv(r)).all() for r in refs)
