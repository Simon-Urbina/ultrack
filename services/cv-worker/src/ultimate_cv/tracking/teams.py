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


def _features(hsv: np.ndarray) -> np.ndarray:
    """HSV con el tono como ángulo: así el rojo no queda partido en dos, y en colores apagados el tono pesa poco."""
    hsv = np.asarray(hsv, dtype=float).reshape(-1, 3)
    angle = hsv[:, 0] * np.pi / 90
    return np.c_[np.cos(angle) * hsv[:, 1], np.sin(angle) * hsv[:, 1], hsv[:, 2]] / 100


class TeamClassifier:
    """Se ajusta con muestras de quienes están dentro de la cancha y luego dice a qué equipo se parece cada color.

    A es siempre el equipo de camiseta más clara, para poder asignar los nombres antes de procesar.
    """

    def __init__(self):
        self.centers: np.ndarray | None = None

    def fit(self, colors: np.ndarray) -> None:
        centers = KMeans(n_clusters=2, n_init=10, random_state=0).fit(_features(colors)).cluster_centers_
        self.centers = centers[np.argsort(-centers[:, 2])]

    def side(self, colors: np.ndarray) -> np.ndarray:
        """(N,) entre 0 (equipo A) y 1 (equipo B); 0.5 mientras no se haya ajustado."""
        if self.centers is None:
            return np.full(len(colors), 0.5)
        axis = self.centers[1] - self.centers[0]
        return np.clip((_features(colors) - self.centers[0]) @ axis / (axis @ axis), -0.3, 1.3)

    def distance(self, colors: np.ndarray) -> np.ndarray:
        """(N,) diferencia con el color del equipo más parecido; alta en árbitros y personal."""
        if self.centers is None:
            return np.zeros(len(colors))
        return np.linalg.norm(_features(colors)[:, None] - self.centers[None], axis=2).min(axis=1)

    def label(self, side: float) -> str:
        return "?" if self.centers is None else "A" if side < 0.5 else "B"
