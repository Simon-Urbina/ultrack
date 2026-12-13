import cv2
import numpy as np

from ultimate_cv.calibration.camera import MAX_STRETCH, NEW_MAP_AFTER, CameraTracker, _ransac, _stretch, overlay_mask

W, H = 960, 540


def _scene(seed: int) -> np.ndarray:
    """Fondo con textura, más grande que el cuadro."""
    rng = np.random.default_rng(seed)
    img = np.full((1400, 3000, 3), 90, np.uint8)
    for _ in range(2500):
        x, y = int(rng.integers(0, 3000)), int(rng.integers(0, 1400))
        c = [int(v) for v in rng.integers(0, 255, 3)]
        cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))), c, -1)
    return img


def _pose(pan: float, zoom: float) -> np.ndarray:
    """Escena -> cuadro."""
    return np.array([[zoom, 0, -pan * zoom], [0, zoom, -300 * zoom], [1e-5, 0, 1]])


def _shot(scene, pose):
    return cv2.warpPerspective(scene, pose, (W, H))


def _error_px(to_ref, pose, ref_pose):
    pts = np.float32([[[100, 100]], [[860, 100]], [[860, 440]], [[100, 440]]])
    real = ref_pose @ np.linalg.inv(pose)
    return np.abs(cv2.perspectiveTransform(pts, to_ref) - cv2.perspectiveTransform(pts, real)).max()


def test_follows_pan_and_zoom_without_drift():
    scene, cam = _scene(0), CameraTracker()
    poses = [_pose(200 + 8 * i, 1 + 0.002 * i) for i in range(100)]
    for p in poses:
        to_ref = cam.update(_shot(scene, p))
        assert to_ref is not None and not cam.cut
        assert _error_px(to_ref, p, poses[0]) < 3


def test_cut_to_unknown_shot_then_back():
    scene, other, cam = _scene(0), _scene(1), CameraTracker()
    a, b = _pose(200, 1), _pose(260, 1.1)
    cam.update(_shot(scene, a))
    assert cam.update(_shot(other, a)) is None and cam.cut      # toma distinta: sin ubicar
    back = cam.update(_shot(scene, b))                          # vuelve a la cámara conocida
    assert back is not None and cam.cut
    assert _error_px(back, b, a) < 3


def test_ignores_moving_people():
    scene, cam = _scene(0), CameraTracker()
    person = _scene(2)[:400, :420]                               # gran bloque que se mueve al revés que la cámara
    for i in range(20):
        p, x = _pose(200 + 5 * i, 1), 20 + 15 * i
        f = _shot(scene, p)
        f[60:460, x: x + 420] = person
        to_ref = cam.update(f, np.array([[x, 60, x + 420, 460]]))
    assert _error_px(to_ref, p, _pose(200, 1)) < 3


def test_opens_new_map_for_another_camera():
    scene, other, cam = _scene(0), _scene(1), CameraTracker()
    cam.update(_shot(scene, _pose(200, 1)))
    for i in range(NEW_MAP_AFTER + 5):
        to_ref = cam.update(_shot(other, _pose(200 + i, 1)))
    assert to_ref is not None and cam.map_id == 1
    for _ in range(2):
        cam.update(_shot(scene, _pose(220, 1)))
    assert cam.map_id == 0                                       # reconoce la primera cámara al volver


def test_scoreboard_does_not_link_different_shots():
    """El marcador sobreimpreso es idéntico en todas las tomas: sin máscara, otra toma se confunde con la primera."""
    board = _scene(3)[:110, :700]

    def shot(scene, pan):
        f = _shot(cv2.GaussianBlur(scene, (0, 0), 6), _pose(pan, 1))
        f[420:530, 130:830] = board
        return f

    a, b = [shot(_scene(0), 200 + 60 * i) for i in range(10)], [shot(_scene(1), 200 + 60 * i) for i in range(10)]
    blind, cam = CameraTracker(), CameraTracker(overlay=overlay_mask(a + b))
    for c in (blind, cam):
        c.update(a[0])
        c.update(b[0])
    assert blind.to_ref is not None                              # el fallo que evita la máscara
    assert cam.to_ref is None


def test_dissolve_to_another_camera_is_not_chained():
    """En un fundido el flujo óptico nunca se rompe, pero la toma nueva no puede heredar la posición de la anterior."""
    scene, other, cam = _scene(0), _scene(1), CameraTracker()
    for i in range(40):
        cam.update(_shot(scene, _pose(200 + 2 * i, 1)))
    cuts, voided = 0, 0
    for i in range(140):
        new, old = _shot(other, _pose(200 + 2 * i, 1)), _shot(scene, _pose(280 + 2 * i, 1))
        mix = min(i / 45, 1.0)                                   # 0,75 s de fundido a 60 fps
        cam.update(cv2.addWeighted(new, mix, old, 1 - mix, 0))
        cuts += cam.cut
        voided = max(voided, cam.discard)
    assert cuts >= 1
    assert cam.to_ref is not None and cam.map_id == 1
    assert len(cam.keys) <= 4                                    # antes guardaba un cuadro clave por frame
    assert cam.update(_shot(scene, _pose(230, 1))) is not None or cam.map_id == 0


def test_rejects_matches_that_flatten_the_image():
    src = np.random.default_rng(0).uniform([0, 0], [900, 500], (60, 2)).astype(np.float32)
    assert _ransac(src, src * [0.9, 0.08] + [30, 200], 0.3) is None      # aplastada sobre una línea
    assert _ransac(src, src * [-1, 1] + [900, 0], 0.3) is None           # reflejada
    assert _ransac(src, src * 0.4 + [100, 50], 0.3) is not None          # solo zoom
    f, a = 800.0, np.radians(50)                                         # giro de 50 grados
    k = np.array([[f, 0, 480], [0, f, 270], [0, 0, 1]])
    turn = k @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.linalg.inv(k)
    assert _stretch(turn, np.array([480, 270])) < MAX_STRETCH


def test_a_view_collapsed_to_a_point_is_rejected():
    assert _stretch(np.diag([2.0, 2.0, 1.0]), np.array([100.0, 100.0])) == 1
    assert _stretch(np.diag([0.01, 0.01, 1.0]), np.array([100.0, 100.0])) == np.inf
