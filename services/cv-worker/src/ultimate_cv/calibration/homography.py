"""Homografía píxeles -> metros sobre la cancha virtual de 100 x 37 m.

Las 4 esquinas se marcan en orden: sup-izq, sup-der, inf-der, inf-izq
(vistas desde la cámara), correspondientes a las esquinas exteriores de la cancha.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from ultimate_cv.config import FIELD_LENGTH_M, FIELD_WIDTH_M

FIELD_CORNERS_M = np.array(
    [[0.0, 0.0], [FIELD_LENGTH_M, 0.0], [FIELD_LENGTH_M, FIELD_WIDTH_M], [0.0, FIELD_WIDTH_M]],
    dtype=np.float32,
)


def compute_homography(pixel_corners: np.ndarray) -> np.ndarray:
    """Matriz 3x3 que proyecta píxeles al plano de la cancha (metros)."""
    src = np.asarray(pixel_corners, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, FIELD_CORNERS_M)


def project_points(h: np.ndarray, points_px: np.ndarray) -> np.ndarray:
    """Proyecta puntos (N, 2) en píxeles a metros (N, 2)."""
    pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def to_json(h: np.ndarray) -> str:
    return json.dumps(np.asarray(h).tolist())


def from_json(data: str | list) -> np.ndarray:
    return np.array(json.loads(data) if isinstance(data, str) else data, dtype=np.float64)


def pick_corners_interactive(frame: np.ndarray, display_width: int = 1600) -> np.ndarray:
    """Abre una ventana para hacer clic en las 4 esquinas. Enter confirma, r reinicia."""
    scale = display_width / frame.shape[1]
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    clicks: list[tuple[float, float]] = []
    labels = ["sup-izq", "sup-der", "inf-der", "inf-izq"]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x / scale, y / scale))

    win = "Calibracion: clic en las 4 esquinas (Enter = OK, r = reiniciar, Esc = salir)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = view.copy()
        for i, (x, y) in enumerate(clicks):
            p = (int(x * scale), int(y * scale))
            cv2.circle(canvas, p, 6, (0, 255, 255), -1)
            cv2.putText(canvas, labels[i], (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(clicks) < 4:
            cv2.putText(canvas, f"Siguiente: {labels[len(clicks)]}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            clicks.clear()
        elif key == 13 and len(clicks) == 4:
            break
        elif key == 27:
            cv2.destroyWindow(win)
            raise SystemExit("Calibración cancelada")
    cv2.destroyWindow(win)
    return np.array(clicks, dtype=np.float32)
