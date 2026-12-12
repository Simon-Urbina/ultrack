"""Modelo de Valor Esperado de Posesión (EPV) con LightGBM en CPU.

Paso 6 del roadmap: se entrena cuando haya >15.000 pases minados en PostgreSQL.
Por ahora define las features y la interfaz para que el resto del sistema no cambie.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ultimate_cv.config import FIELD_LENGTH_M, FIELD_WIDTH_M

FEATURES = ["x_to_goal", "y_from_center", "n_def_within_5m", "n_off_downfield", "stall_proxy"]


def featurize(x: float, y: float, attack_dir: int, offense: list[tuple], defense: list[tuple]) -> np.ndarray:
    x_to_goal = (FIELD_LENGTH_M - x) if attack_dir > 0 else x
    near_def = sum(1 for d in defense if np.hypot(d[0] - x, d[1] - y) < 5)
    downfield = sum(1 for o in offense if (o[0] - x) * attack_dir > 0)
    return np.array([x_to_goal, abs(y - FIELD_WIDTH_M / 2), near_def, downfield, 0.0], dtype=np.float32)


def augment_mirror(x: float, y: float) -> list[tuple[float, float]]:
    """Reflexiones horizontal/vertical para cuadruplicar datos (sección 6 del blueprint)."""
    return [(x, y), (FIELD_LENGTH_M - x, y), (x, FIELD_WIDTH_M - y), (FIELD_LENGTH_M - x, FIELD_WIDTH_M - y)]


class EPVModel:
    def __init__(self, path: Path | None = None):
        self.booster = None
        if path and path.exists():
            import lightgbm as lgb

            self.booster = lgb.Booster(model_file=str(path))

    def predict(self, feats: np.ndarray) -> float | None:
        if self.booster is None:
            return None  # sin modelo entrenado todavía
        return float(self.booster.predict(feats.reshape(1, -1))[0])
