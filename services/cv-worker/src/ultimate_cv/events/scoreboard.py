"""Lee el marcador de la transmisión: puntos de cada equipo y tiempo (primera o segunda parte).

El de Ultiworld es el mismo gráfico, en el mismo sitio y con la misma letra en todos sus partidos: basta comparar formas.
En cualquier otro, digits.py busca dónde están los puntos.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from ultimate_cv.events.digits import ScoreSlots, locate_score

# (x0, y0, x1, y1) en 1920x1080
LEFT_BOX, RIGHT_BOX, PERIOD_BOX = (783, 962, 868, 1016), (1300, 962, 1385, 1016), (1403, 962, 1487, 1018)
CLOCK_BOX = (1403, 962, 1650, 1014)  # la parte y el reloj, o un aviso: GAME TO 14, SOFT CAP, UNIVERSE, HALFTIME, FINAL...
ARROW_BOXES = {"left": (877, 985, 882, 996), "right": (1393, 985, 1399, 996)}  # punta blanca junto a los puntos
DIGIT_H, DIGIT_W = 46, 44
DIGIT_MIN_HEIGHT = 39  # los dígitos miden de 41 a 43 px de alto
MAX_DIFF = 0.1         # fracción de píxeles distintos de la plantilla
MIN_WHITE = 0.6        # de CLOCK_BOX, que siempre es texto oscuro sobre blanco

LOCATE_FRAMES = 120    # repartidos por todo el video
HALF_AT = 8            # la segunda parte empieza cuando alguien llega a 8, en partidos a 15
NEXT_HOLD_SEC = 2.0    # cuánto debe durar en pantalla el marcador que toca (un punto más)
NOTICE_MAX_JUMP = 3    # puntos: un aviso con más diferencia es de la repetición de otro partido
JUMP_HOLD_SEC = 20.0   # y cualquier otro: los resúmenes enseñan marcadores viejos unos segundos

_templates = cv2.imread(str(Path(__file__).with_name("scoreboard_digits.png")), cv2.IMREAD_GRAYSCALE)
DIGITS = np.array(np.hsplit(_templates, 10)) > 127
PERIODS = np.array(np.hsplit(cv2.imread(str(Path(__file__).with_name("scoreboard_periods.png")), cv2.IMREAD_GRAYSCALE), 2)) > 127


class Score(NamedTuple):
    left: int   # o el de arriba
    right: int  # o el de abajo
    half: int  # 1 o 2; 0 si un aviso la tapa

    @property
    def total(self) -> int:
        return self.left + self.right


def read_score(frame: np.ndarray) -> Score | None:
    """Marcador de Ultiworld en un frame BGR completo. None si no está en pantalla o es otro."""
    half = _closest(_crop(frame, PERIOD_BOX) < 128, PERIODS)
    if half is None and (_crop(frame, CLOCK_BOX) > 200).mean() < MIN_WHITE:
        return None
    left, right = _number(_crop(frame, LEFT_BOX)), _number(_crop(frame, RIGHT_BOX))
    return None if left is None or right is None else Score(left, right, 0 if half is None else half + 1)


def read_receiver(frame: np.ndarray) -> str | None:
    """Lado del marcador de Ultiworld ("left" o "right") que señala la flecha: el equipo que recibe el pull de este punto."""
    lit = [side for side, box in ARROW_BOXES.items() if _crop(frame, box).min() > 215]
    return lit[0] if len(lit) == 1 else None


def find_reader(video_path: str) -> Callable[[np.ndarray], Score | None]:
    """Función que lee el marcador de este video. Si no tiene, siempre devuelve None."""
    if any(read_score(f) for f in _samples(video_path, 12)):
        return read_score
    slots = locate_score(_samples(video_path, LOCATE_FRAMES))
    return lambda frame: read_slots(frame, slots)


def read_slots(frame: np.ndarray, slots: ScoreSlots | None) -> Score | None:
    """shortcut: deduce la parte por los puntos. Falla si el medio tiempo llega por reloj o se juega por cuartos (UFA)."""
    points = slots and slots.read(frame)
    return Score(*points, 2 if max(points) >= HALF_AT else 1) if points else None


def _samples(video_path: str, n: int):
    cap = cv2.VideoCapture(video_path)
    try:
        for k in np.linspace(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, frame = cap.read()
            if ok:
                yield frame
    finally:
        cap.release()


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

    def known_half(self, reading: Score | None) -> Score | None:
        """La lectura con la parte que se está jugando, si un aviso la tapaba. None si ese aviso no sigue a este marcador."""
        if reading is None or reading.half:
            return reading
        old = self.score
        if old is None:
            return reading._replace(half=2 if max(reading[:2]) >= HALF_AT else 1)
        follows = reading.left >= old.left and reading.right >= old.right and reading.total - old.total <= NOTICE_MAX_JUMP
        return reading._replace(half=old.half) if follows else None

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
