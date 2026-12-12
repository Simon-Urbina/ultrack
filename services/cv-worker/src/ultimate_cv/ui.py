"""Piezas comunes de las ventanas de OpenCV."""
from __future__ import annotations

import cv2
import numpy as np

VOLT = (58, 255, 212)  # #D4FF3A en BGR
LENS, ZOOM = 300, 6


def lens(frame: np.ndarray, x: float, y: float, box: tuple[float, float] = (2, 2)) -> np.ndarray:
    """Recorte ampliado centrado en (x, y), con una caja de box = (ancho, alto) píxeles en el centro."""
    half = LENS // ZOOM // 2
    pad = cv2.copyMakeBorder(frame[max(int(y) - half, 0): int(y) + half, max(int(x) - half, 0): int(x) + half],
                             max(half - int(y), 0), max(int(y) + half - frame.shape[0], 0),
                             max(half - int(x), 0), max(int(x) + half - frame.shape[1], 0), cv2.BORDER_CONSTANT)
    out = cv2.resize(pad, (LENS, LENS), interpolation=cv2.INTER_NEAREST)
    c, w, h = LENS // 2, int(box[0] * ZOOM / 2), int(box[1] * ZOOM / 2)
    cv2.rectangle(out, (c - w, c - h), (c + w, c + h), VOLT, 1)
    cv2.rectangle(out, (0, 0), (LENS - 1, LENS - 1), VOLT, 2)
    return out
