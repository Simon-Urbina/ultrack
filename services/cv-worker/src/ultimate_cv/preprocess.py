"""Limpieza de transmisiones: conserva solo los tramos de toma general elevada.

Una muestra (frame a baja resolución, cada 1/SAMPLE_FPS s) es "general" si hay mucho pasto en cuadro,
se ven varios jugadores y ninguno aparece grande (estudio, entrevistas, primeros planos y gráficos fallan
alguna de las tres). Las etiquetas se suavizan con una ventana de mayoría y se aceptan los tramos
continuos que duran lo suficiente; así una toma de estudio con pasto de fondo no se cuela.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SAMPLE_FPS = 2.0
MIN_GREEN = 0.30         # fracción mínima de pasto (verde o seco) en el cuadro
MAX_PERSON_H = 0.28      # altura de la persona más grande / alto del cuadro (más = primer plano)
MIN_PERSONS = 3
SMOOTH = 5               # ventana de mayoría en muestras (2,5 s)
MIN_SEG_SEC = 4.0
MERGE_GAP_SEC = 1.0


@dataclass
class Sample:
    t: float
    green: float
    person_h: float      # altura relativa de la persona más grande; 1.0 si no hay personas
    persons: int

    @property
    def wide(self) -> bool:
        return self.green >= MIN_GREEN and self.persons >= MIN_PERSONS and self.person_h <= MAX_PERSON_H


def green_ratio(bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # 15+ incluye pasto seco pajizo (USA-Colombia WUC 2024 queda en H 22-24; con 25 se perdía el partido entero)
    mask = cv2.inRange(hsv, (15, 40, 40), (90, 255, 255))
    return float(mask.mean() / 255)


def valid_segments(samples: list[Sample]) -> list[tuple[float, float]]:
    """Rangos [inicio, fin] en segundos de los tramos útiles, fusionando huecos pequeños."""
    if not samples:
        return []
    step = 1.0 / SAMPLE_FPS
    flags = np.array([s.wide for s in samples], dtype=float)
    smooth = np.convolve(flags, np.ones(SMOOTH) / SMOOTH, mode="same") > 0.5

    segs: list[tuple[float, float]] = []
    start = None
    for s, ok in zip(samples + [None], list(smooth) + [False]):
        if ok and start is None:
            start = s.t
        elif not ok and start is not None:
            end = (s.t if s else samples[-1].t + step)
            if segs and start - segs[-1][1] <= MERGE_GAP_SEC:
                segs[-1] = (segs[-1][0], end)
            else:
                segs.append((start, end))
            start = None
    return [(a, b) for a, b in segs if b - a >= MIN_SEG_SEC]
