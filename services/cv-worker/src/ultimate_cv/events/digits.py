"""Encuentra y lee el marcador de una transmisión sin conocer su diseño.

Los puntos son los dos números que están siempre en el mismo sitio y suben de uno en uno durante el partido;
el reloj cambia a cada rato y el puesto o el dorsal no cambian. La parte, si se ve (1st a 4th en la UFA), es un número
más chico cerca de los puntos que va de 1 a 4 sin bajar nunca. Los dígitos se comparan con las formas de más de 300
tipografías (digit_shapes.npz).
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

SHAPE_H, SHAPE_W = 32, 24
MAX_DIFF = 0.2                        # fracción de píxeles distintos de la forma más parecida
MIN_HEIGHT, MAX_HEIGHT = 16, 70       # de los dígitos, en px de un video de 1080
LEVELS = range(60, 221, 32)           # umbrales de gris: cada diseño tiene su contraste
MAX_POINTS = 40
MIN_SEEN = 0.25                       # fracción de las muestras donde debe verse el marcador
PERIOD_NEAR = 12                      # la parte está a menos de tantos altos de los puntos

_data = np.load(Path(__file__).with_name("digit_shapes.npz"))
_SHAPES = np.unpackbits(_data["shapes"], axis=1).astype(np.float32)
_LABELS = _data["labels"]


class Number(NamedTuple):
    cx: float
    y: int
    h: int
    value: int
    diff: float  # qué tan distinto es de la tipografía más parecida


class ScoreSlots(NamedTuple):
    """Dónde están los puntos de cada equipo: primero el de la izquierda, o el de arriba."""
    first: tuple[float, int, int]  # centro x, y, alto
    second: tuple[float, int, int]
    period: tuple[float, int, int] | None = None  # la parte o el cuarto, si el marcador la muestra

    def read(self, frame: np.ndarray) -> tuple[int, int, int] | None:
        """Puntos de cada uno y parte; la parte es 0 si no se ve."""
        gray = _gray_1080(frame)
        a, b = (_read_slot(gray, s) for s in (self.first, self.second))
        period = self.period and _read_slot(gray, self.period)
        return None if a is None or b is None else (a, b, period if period in (1, 2, 3, 4) else 0)


def read_numbers(gray: np.ndarray) -> list[Number]:
    """Números de una o dos cifras. El mismo puede salir varias veces, uno por umbral."""
    out = []
    for level in LEVELS:
        for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
            _, mask = cv2.threshold(gray, level, 255, mode)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            h, w = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
            ok = (h >= MIN_HEIGHT) & (h <= MAX_HEIGHT) & (w <= h) & (w >= h * 0.12) & (stats[:, cv2.CC_STAT_AREA] >= w * h * 0.25)
            ids = np.flatnonzero(ok[1:]) + 1
            if len(ids):
                out += _group(_classify(labels, stats, ids))
    return out


def _classify(labels: np.ndarray, stats: np.ndarray, ids: np.ndarray) -> list[tuple[int, int, int, int, int, float]]:
    shapes = np.zeros((len(ids), SHAPE_H, SHAPE_W), np.float32)
    for k, i in enumerate(ids):
        x, y, w, h = stats[i, :4]
        nw = max(1, min(SHAPE_W, round(w * SHAPE_H / h)))
        glyph = cv2.resize((labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255, (nw, SHAPE_H), interpolation=cv2.INTER_AREA)
        left = (SHAPE_W - nw) // 2
        shapes[k, :, left:left + nw] = glyph > 127
    flat = shapes.reshape(len(ids), -1)
    diff = (flat.sum(1)[:, None] + _SHAPES.sum(1)[None] - 2 * flat @ _SHAPES.T) / flat.shape[1]
    best = diff.argmin(1)
    return [(*(int(v) for v in stats[i, :4]), int(_LABELS[b]) if diff[k, b] <= MAX_DIFF else -1, float(diff[k, b]))
            for k, (i, b) in enumerate(zip(ids, best))]


def _group(digits: list[tuple[int, int, int, int, int, float]]) -> list[Number]:
    """Une las cifras vecinas del mismo alto. Si junto a una hay algo que no es una cifra, es una palabra."""
    runs: list[list[tuple[int, int, int, int, int, float]]] = []
    for d in sorted(digits):
        for run in runs:
            x, y, w, h = run[-1][:4]
            if abs(d[1] - y) <= 2 and abs(d[3] - h) <= 3 and -2 <= d[0] - (x + w) <= 0.45 * h:
                run.append(d)
                break
        else:
            runs.append([d])
    return [Number((r[0][0] + r[-1][0] + r[-1][2]) / 2, r[0][1], r[0][3], int("".join(str(d[4]) for d in r)), max(d[5] for d in r))
            for r in runs if len(r) <= 2 and all(d[4] >= 0 for d in r)]


def _gray_1080(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    return gray if h == 1080 else cv2.resize(gray, (round(w * 1080 / h), 1080))


def locate_score(frames: Iterable[np.ndarray]) -> ScoreSlots | None:
    """frames: muestras de todo el partido, en orden. None si no hay un marcador que se entienda."""
    places: list[dict] = []  # cada sitio donde aparece un número: su posición y lo que se leyó en cada muestra
    n = 0
    for n, frame in enumerate(frames, 1):
        for num in sorted(read_numbers(_gray_1080(frame)), key=lambda m: m.diff):
            if num.value > MAX_POINTS:
                continue
            for p in places:
                if abs(p["y"] - num.y) <= 3 and abs(p["h"] - num.h) <= 4 and abs(p["cx"] - num.cx) <= 0.5 * num.h:
                    p["read"].setdefault(n, num.value)  # la primera es la más parecida
                    break
            else:
                places.append({"cx": num.cx, "y": num.y, "h": num.h, "read": {n: num.value}})
    scores = [p for p in places if len(p["read"]) >= MIN_SEEN * n and _counts_points(list(p["read"].values()))]
    best, best_seen = None, 0
    for i, a in enumerate(scores):
        for b in scores[i + 1:]:
            same_row, same_column = abs(a["y"] - b["y"]) <= 4, abs(a["cx"] - b["cx"]) <= a["h"]
            seen = len(a["read"].keys() & b["read"].keys())
            if abs(a["h"] - b["h"]) <= 4 and (same_row or same_column) and seen > best_seen:
                first, second = sorted((a, b), key=lambda p: p["cx"] if same_row else p["y"])
                best, best_seen = ScoreSlots(*((p["cx"], p["y"], p["h"]) for p in (first, second))), seen
    if best is None:
        return None
    cx, y, h = best.second
    periods = [p for p in places if len(p["read"]) >= MIN_SEEN * n and (p["cx"], p["y"], p["h"]) not in best
               and math.dist((p["cx"], p["y"]), (cx, y)) <= PERIOD_NEAR * h and _counts_periods(list(p["read"].values()))]
    if periods:
        p = max(periods, key=lambda p: len(p["read"]))
        best = best._replace(period=(p["cx"], p["y"], p["h"]))
    return best


def _counts_periods(values: list[int]) -> bool:
    """De 1 a 4, sin bajar salvo alguna lectura suelta, y cambia al menos una vez."""
    ok = np.isin(values, (1, 2, 3, 4))
    steps = np.diff(np.array(values)[ok])
    return ok.mean() >= 0.9 and len(set(np.array(values)[ok])) >= 2 and np.mean(steps >= 0) >= 0.95


def _counts_points(values: list[int]) -> bool:
    """Sube casi siempre de a poco. Se toleran lecturas sueltas de repeticiones y resúmenes."""
    steps, third = np.diff(values), max(1, len(values) // 3)
    grows = np.median(values[-third:]) - np.median(values[:third]) >= 1
    return grows and np.mean((steps == 0) | (steps == 1)) >= 0.8 and np.mean(steps == 1) <= 0.5


def _read_slot(gray: np.ndarray, slot: tuple[float, int, int]) -> int | None:
    cx, y, h = slot
    x0, y0 = max(0, int(cx - 1.6 * h)), max(0, y - h // 2)
    crop = gray[y0:y + h + h // 2, x0:int(cx + 1.6 * h)]
    near = [m for m in read_numbers(crop)
            if abs(m.y + y0 - y) <= 3 and abs(m.h - h) <= 4 and abs(m.cx + x0 - cx) <= 0.5 * h]
    return min(near, key=lambda m: m.diff).value if near else None
