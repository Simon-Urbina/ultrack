"""Asignación de equipo por color de camiseta (HSV + KMeans de 2 clusters)."""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans


def torso_color(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Color HSV medio de la mitad superior del bbox (torso), ignorando el pasto."""
    x1, y1, x2, y2 = box.astype(int)
    h = y2 - y1
    crop = frame[max(y1 + int(0.15 * h), 0): max(y1 + int(0.5 * h), 0), max(x1, 0): max(x2, 0)]
    if crop.size == 0:
        return np.zeros(3, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    green = (hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60)
    hsv = hsv[~green] if (~green).sum() > 10 else hsv
    return hsv.mean(axis=0)


class TeamClassifier:
    """Se ajusta con muestras de los primeros frames y luego predice 'A' o 'B'."""

    def __init__(self):
        self.km: KMeans | None = None

    def fit(self, colors: np.ndarray) -> None:
        self.km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(colors)

    def predict(self, colors: np.ndarray) -> list[str]:
        if self.km is None or len(colors) == 0:
            return ["?"] * len(colors)
        return ["A" if c == 0 else "B" for c in self.km.predict(colors)]
