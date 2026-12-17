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

from ultimate_cv.events.digits import ScoreSlots, _gray_1080, locate_score, read_numbers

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
HALF_CAP_SEC = 55 * 60  # WFDF: pasado este tiempo, el medio tiempo llega con un punto más que el mejor (A4.4)
GAME_TO = 15           # WFDF; el aviso GAME TO N de Ultiworld dice si un límite de tiempo lo bajó
NEXT_HOLD_SEC = 2.0    # cuánto debe durar en pantalla el marcador que toca (un punto más)
NOTICE_MAX_JUMP = 3    # puntos: un aviso con más diferencia es de la repetición de otro partido
JUMP_HOLD_SEC = 20.0   # y cualquier otro: los resúmenes enseñan marcadores viejos unos segundos

_templates = cv2.imread(str(Path(__file__).with_name("scoreboard_digits.png")), cv2.IMREAD_GRAYSCALE)
DIGITS = np.array(np.hsplit(_templates, 10)) > 127
PERIODS = np.array(np.hsplit(cv2.imread(str(Path(__file__).with_name("scoreboard_periods.png")), cv2.IMREAD_GRAYSCALE), 2)) > 127


class Score(NamedTuple):
    left: int   # o el de arriba
    right: int  # o el de abajo
    half: int  # la parte: 1 o 2, o el cuarto de 1 a 4 en la UFA; 0 si un aviso la tapa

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


def find_reader(video_path: str) -> tuple[Callable[[np.ndarray], Score | None], bool]:
    """Función que lee el marcador de este video (si no tiene, siempre devuelve None), y si muestra la parte."""
    if any(read_score(f) for f in _samples(video_path, 12)):
        return read_score, True
    slots = locate_score(_samples(video_path, LOCATE_FRAMES))
    return (lambda frame: read_slots(frame, slots)), bool(slots and slots.period)


def read_slots(frame: np.ndarray, slots: ScoreSlots | None) -> Score | None:
    """Si el marcador no muestra la parte, la deduce por los puntos; ScoreTracker añade el medio tiempo por reloj."""
    read = slots and slots.read(frame)
    if not read:
        return None
    *points, period = read
    return Score(*points, period if slots.period else 2 if max(points) >= HALF_AT else 1)


def read_game_to(frame: np.ndarray) -> int | None:
    """Puntos del aviso GAME TO N de Ultiworld. Llamar solo cuando un aviso tapa el reloj: si no, leería el reloj."""
    x0, y0, x1, y1 = CLOCK_BOX
    numbers = [n for n in read_numbers(_gray_1080(frame)[y0:y1, x0:x1]) if 5 <= n.value <= 21]
    return max(numbers, key=lambda n: n.cx).value if numbers else None  # «TO» puede leerse como 10


def winning_point(score: Score | None, game_to: int | None, light_score: str | None) -> str | None:
    """Equipo que anotó el punto final si la transmisión terminó sin mostrarlo: el único que estaba a uno de ganar.

    shortcut: supone que el video llega hasta el final del partido; en un empate a uno de ganar no se sabe quién fue.
    """
    if score is None or game_to is None or light_score is None:
        return None
    lead = max(score.left, score.right)
    if lead != game_to - 1 or score.left == score.right:
        return None
    return "A" if (score.left == lead) == (light_score == "left") else "B"


def corrected_goal(change: tuple[Score | None, Score], light_score: str | None) -> tuple[str, str | None] | None:
    """El marcador le quitó un punto a un equipo: (a quién, a quién se lo dio o None si a nadie).

    Solo un punto: si bajan más, es un resumen o la repetición de otro partido, no una corrección.
    """
    before, now = change
    if before is None or light_score is None:
        return None
    left, right = now.left - before.left, now.right - before.right
    if (left, right) in ((-1, 0), (-1, 1)):
        lost, gained = "left", right > 0
    elif (left, right) in ((0, -1), (1, -1)):
        lost, gained = "right", left > 0
    else:
        return None
    loser = "A" if lost == light_score else "B"
    return loser, ("B" if loser == "A" else "A") if gained else None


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
    y cada parte (o cuarto, en la UFA) empieza con los lados contrarios a los del comienzo de la anterior.

    half_cap_frame: frame en que se cumple el límite del medio tiempo, si el marcador no muestra la parte.
    """

    def __init__(self, fps: float, half_cap_frame: int | None = None) -> None:
        self.fps = fps
        self.score: Score | None = None
        self.flipped = False
        self._seen: tuple[Score, int] | None = None  # (lectura distinta de la vigente, frame en que apareció)
        self._period_total = 0  # puntos que había al empezar la parte que se juega
        self._half_cap = half_cap_frame
        self._half_target: int | None = None  # medio tiempo con estos puntos, tras el límite de tiempo

    def known_half(self, reading: Score | None) -> Score | None:
        """La lectura con la parte que se está jugando, si un aviso la tapaba. None si ese aviso no sigue a este marcador."""
        if reading and reading.half == 1 and self._half_target and max(reading[:2]) >= self._half_target:
            return reading._replace(half=2)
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
                at_start = self.flipped ^ ((before.total - self._period_total) % 2 == 1)
                self.flipped, self._period_total = not at_start, reading.total
            else:
                self.flipped ^= (reading.total - before.total) % 2 == 1
        if (self._half_cap is not None and frame_idx >= self._half_cap and self._half_target is None
                and before is not None and reading.half == 1):  # el punto que se jugaba al cumplirse el tiempo
            self._half_target = max(reading[:2]) + 1
        return before, reading

    def _is_next(self, new: Score) -> bool:
        old = self.score
        return (old is not None and new.left >= old.left and new.right >= old.right and new.half >= old.half
                and new.total - old.total <= 1)
