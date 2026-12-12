"""Lee el marcador de las transmisiones de Ultiworld: puntos de cada equipo y tiempo (1ST o 2ND).

Es el mismo gráfico, en el mismo sitio y con la misma letra en todos sus partidos, así que basta comparar formas.
shortcut: solo conoce ese marcador; con otro devuelve None. Para añadir uno hacen falta sus cajas y sus plantillas.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# (x0, y0, x1, y1) en 1920x1080
LEFT_BOX, RIGHT_BOX, PERIOD_BOX = (783, 962, 868, 1016), (1300, 962, 1385, 1016), (1403, 962, 1487, 1018)
DIGIT_H, DIGIT_W = 46, 44
DIGIT_MIN_HEIGHT = 39  # los dígitos miden de 41 a 43 px de alto
MAX_DIFF = 0.1         # fracción de píxeles distintos de la plantilla

NEXT_HOLD_SEC = 2.0    # cuánto debe durar en pantalla el marcador que toca (un punto más)
JUMP_HOLD_SEC = 20.0   # y cualquier otro: los resúmenes enseñan marcadores viejos unos segundos

_templates = cv2.imread(str(Path(__file__).with_name("scoreboard_digits.png")), cv2.IMREAD_GRAYSCALE)
DIGITS = np.array(np.hsplit(_templates, 10)) > 127
PERIODS = np.array(np.hsplit(cv2.imread(str(Path(__file__).with_name("scoreboard_periods.png")), cv2.IMREAD_GRAYSCALE), 2)) > 127


class Score(NamedTuple):
    left: int
    right: int
    half: int  # 1 o 2

    @property
    def total(self) -> int:
        return self.left + self.right


def read_score(frame: np.ndarray) -> Score | None:
    """frame BGR completo. None si el marcador no está en pantalla o no es el que conoce."""
    half = _closest(_crop(frame, PERIOD_BOX) < 128, PERIODS)
    if half is None:
        return None
    left, right = _number(_crop(frame, LEFT_BOX)), _number(_crop(frame, RIGHT_BOX))
    return None if left is None or right is None else Score(left, right, half + 1)


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    crop = frame[round(y0 * h / 1080):round(y1 * h / 1080), round(x0 * w / 1920):round(x1 * w / 1920)]
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (x1 - x0, y1 - y0))


def _closest(shape: np.ndarray, templates: np.ndarray) -> int | None:
    diff = (templates != shape).mean(axis=(1, 2))
    return int(diff.argmin()) if diff.min() <= MAX_DIFF else None


def _number(gray: np.ndarray) -> int | None:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]].mean() > 127:  # números oscuros sobre fondo claro
        mask = 255 - mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    digits = []
    for i in sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_LEFT]):
        x, y, w, h = stats[i, :4]
        if not (DIGIT_MIN_HEIGHT <= h <= DIGIT_H and w <= DIGIT_W):
            continue  # la flecha, la sombra o el borde
        shape = np.zeros((DIGIT_H, DIGIT_W), bool)
        top, left = (DIGIT_H - h) // 2, (DIGIT_W - w) // 2
        shape[top:top + h, left:left + w] = labels[y:y + h, x:x + w] == i
        digit = _closest(shape, DIGITS)
        if digit is None:
            return None
        digits.append(digit)
    return int("".join(map(str, digits))) if 1 <= len(digits) <= 2 else None


class ScoreTracker:
    """Marcador vigente, sin dejarse engañar por repeticiones ni resúmenes.

    `flipped` dice si los equipos atacan al revés que en la primera lectura: cambian de lado con cada punto,
    y la segunda parte empieza con los lados contrarios a los del comienzo del partido.
    """

    def __init__(self, fps: float) -> None:
        self.fps = fps
        self.score: Score | None = None
        self.flipped = False
        self._seen: tuple[Score, int] | None = None  # (lectura distinta de la vigente, frame en que apareció)

    def update(self, frame_idx: int, reading: Score | None) -> tuple[Score | None, Score] | None:
        """(anterior, nuevo) cuando el marcador cambia de verdad; si no, None."""
        if reading is None:
            return None
        if reading == self.score:
            self._seen = None
            return None
        if self._seen is None or self._seen[0] != reading:
            self._seen = (reading, frame_idx)
        if frame_idx - self._seen[1] < (NEXT_HOLD_SEC if self._is_next(reading) else JUMP_HOLD_SEC) * self.fps:
            return None
        before, self.score, self._seen = self.score, reading, None
        if before is not None:
            if reading.half > before.half:
                at_kickoff = self.flipped ^ (before.total % 2 == 1)
                self.flipped = not at_kickoff
            else:
                self.flipped ^= (reading.total - before.total) % 2 == 1
        return before, reading

    def _is_next(self, new: Score) -> bool:
        old = self.score
        return (old is not None and new.left >= old.left and new.right >= old.right and new.half >= old.half
                and new.total - old.total <= 1)
