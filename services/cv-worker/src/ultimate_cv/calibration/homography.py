"""Homografía píxeles -> metros sobre la cancha virtual de 100 x 37 m.

Las 4 esquinas se marcan en orden: sup-izq, sup-der, inf-der, inf-izq
(vistas desde la cámara), correspondientes a las esquinas exteriores de la cancha.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from ultimate_cv.config import FIELD_LENGTH_M, FIELD_WIDTH_M, FIELDS, Field

FIELD_CORNERS_M = np.array(
    [[0.0, 0.0], [FIELD_LENGTH_M, 0.0], [FIELD_LENGTH_M, FIELD_WIDTH_M], [0.0, FIELD_WIDTH_M]],
    dtype=np.float32,
)


def compute_homography(pixel_corners: np.ndarray) -> np.ndarray:
    """Matriz 3x3 que proyecta píxeles al plano de la cancha (metros)."""
    src = np.asarray(pixel_corners, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, FIELD_CORNERS_M)


def fit_landmarks(points: np.ndarray, field_xy: list[tuple[float | None, float | None]]) -> np.ndarray:
    """Homografía a partir de puntos sobre las líneas, cuando no se ven las 4 esquinas a la vez.

    points: (N, 3) homogéneos en el plano del mapa (to_ref @ [x, y, 1]); así se mezclan marcas de frames distintos.
    field_xy: metros de cada punto. Un cruce de líneas da (x, y); un punto cualquiera de una línea da solo una
    coordenada: (None, 37) en la banda cercana, (18, None) en la línea de gol izquierda.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    # Cambio de base para que el sistema quede bien condicionado aunque los píxeles sean miles.
    u, d, _ = np.linalg.svd(pts.T @ pts)
    base = np.diag(1 / np.sqrt(np.maximum(d, 1e-18))) @ u.T
    q = pts @ base.T
    scale = np.array([FIELD_LENGTH_M, FIELD_WIDTH_M])
    rows = []
    for p, coords in zip(q, field_xy):
        for axis, value in enumerate(coords):
            if value is not None:
                row = np.zeros(9)
                row[3 * axis: 3 * axis + 3] = p
                row[6:] = -value / scale[axis] * p
                rows.append(row)
    if len(rows) < 8:
        raise ValueError(f"Faltan marcas: hay {len(rows)} coordenadas y se necesitan al menos 8")
    _, sv, vt = np.linalg.svd(np.array(rows))
    if len(sv) < 8 or sv[7] < 1e-6 * sv[0]:
        raise ValueError("Las marcas no bastan para ubicar la cancha: añade puntos en otras líneas")
    h = np.diag([*scale, 1.0]) @ vt[-1].reshape(3, 3) @ base
    return h / h[2, 2]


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


def near_field(xy: np.ndarray, margin_m: float, field: Field = FIELDS["wfdf"]) -> np.ndarray:
    """Máscara de posiciones a menos de margin_m de la cancha. Cerca del horizonte las proyecciones no valen."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return np.all((xy >= -margin_m) & (xy <= np.array([field.length, field.width]) + margin_m), axis=1)
