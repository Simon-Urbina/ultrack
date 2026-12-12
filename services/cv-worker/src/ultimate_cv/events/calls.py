"""Lee los avisos de la transmisión de Ultiworld: falta, pick, travel, violación, offside, lesión o una llamada sin detallar.

Salen en una franja roja encima del reloj.
shortcut: solo en ese diseño. Sin el aviso haría falta reconocer las señas de los jugadores.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

BANNER = (1404, 932, 1654, 952)  # (x0, y0, x1, y1) en 1920x1080
CALLS = ("foul", "pick", "travel", "violation", "offsides", "injury", "call")  # en el orden de las plantillas
TEXT_H, TEXT_W = 16, 128
MAX_DIFF = 0.2      # fracción de píxeles distintos de la plantilla
SAME_CALL_SEC = 10  # el mismo aviso puede parpadear o taparse un momento

_rows = cv2.imread(str(Path(__file__).with_name("call_labels.png")), cv2.IMREAD_GRAYSCALE)
_TEMPLATES = np.array(np.vsplit(_rows, len(CALLS))) > 127


def read_call(frame: np.ndarray) -> str | None:
    """Aviso que hay en pantalla en un frame BGR completo."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = BANNER
    crop = frame[round(y0 * h / 1080):round(y1 * h / 1080), round(x0 * w / 1920):round(x1 * w / 1920)]
    text = _text(cv2.resize(crop, (x1 - x0, y1 - y0)))
    if text is None:
        return None
    diff = (_TEMPLATES != text).mean(axis=(1, 2))
    return CALLS[diff.argmin()] if diff.min() <= MAX_DIFF else None


def _text(banner: np.ndarray) -> np.ndarray | None:
    """Letras blancas sobre rojo, llevadas a un tamaño fijo: el aviso sale en dos tamaños de letra."""
    b, g, r = (banner[..., i].astype(int) for i in range(3))
    white = banner.min(axis=2) > 150
    red = (r - g > 70) & (r > 110) & (g < 90)
    if red.mean() < 0.45 or (red | white).mean() < 0.8 or white.sum() < 100:
        return None
    ys, xs = np.where(white)
    letters = white[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    return cv2.resize(letters, (TEXT_W, TEXT_H), interpolation=cv2.INTER_AREA) > 127


class CallTracker:
    """Cada aviso una sola vez, aunque esté varios segundos en pantalla."""

    def __init__(self, fps: float) -> None:
        self.fps = fps
        self._last: tuple[str, int] | None = None  # (aviso, último frame en que se vio)

    def update(self, frame_idx: int, call: str | None) -> str | None:
        """El aviso cuando aparece; None si no hay o es el mismo de antes."""
        if call is None:
            return None
        new = self._last is None or self._last[0] != call or frame_idx - self._last[1] > SAME_CALL_SEC * self.fps
        self._last = call, frame_idx
        return call if new else None
