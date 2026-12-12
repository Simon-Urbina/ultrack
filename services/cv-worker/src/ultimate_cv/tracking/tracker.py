"""Seguimiento de jugadores sobre la cancha, en metros.

En la imagen, un paneo mueve a todos a la vez y confunde a los seguidores habituales. En metros cada persona solo se
mueve lo que corre, así que basta con emparejar por distancia, velocidad y color de equipo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

# Ajustado con un minuto de dos partidos (60 fps): menos números distintos sin mezclar rivales.
CONFIRM_S = 0.25        # una detección aislada no llega a ser jugador
MAX_LOST_S = 6.0        # tiempo que se espera a quien deja de verse
BASE_REACH_M = 1.5      # error de posición aceptado entre frames seguidos
REACH_SPEED = 8.0       # m/s; cuánto crece el alcance mientras no se le ve
MAX_REACH_M = 10.0
MAX_SPEED = 9.0         # m/s
MAX_SIDE_DIFF = 0.7     # más diferencia de color que esto es un rival (0 = un equipo, 1 = el otro)
SIDE_COST_M = 3.0       # metros que "pesa" una diferencia de color completa
LOST_COST_M = 0.7       # por segundo sin verse: ante la duda gana quien se veía hace menos
MAX_TEAM_DISTANCE = 0.75  # árbitros y personal: 0,85 o más; jugadoras: 0,65 o menos en los dos partidos medidos
SIDE_MEMORY_S = 1.7     # lento a propósito: cuando un rival tapa a otro, el color no debe cambiar de bando


@dataclass
class _Track:
    pos: np.ndarray
    vel: np.ndarray
    side: float
    distance: float
    last: int
    hits: int = 1


class PlayerTracker:
    def __init__(self, fps: float):
        self.fps = fps
        self.confirm = max(1, round(CONFIRM_S * fps))
        self.tracks: dict[int, _Track] = {}
        self.next_id = 1

    def reset(self) -> None:
        """Empieza de cero en un corte. Los números no se repiten."""
        self.tracks = {}

    def side(self, track_id: int) -> float:
        """Equipo del jugador según todo su recorrido: 0 = uno, 1 = el otro."""
        return self.tracks[track_id].side

    def is_player(self, track_id: int) -> bool:
        """False si no viste como ninguno de los dos equipos."""
        return self.tracks[track_id].distance <= MAX_TEAM_DISTANCE

    def update(self, frame_idx: int, xy: np.ndarray, sides: np.ndarray, distances: np.ndarray) -> np.ndarray:
        """xy: (N, 2) en metros; sides y distances: (N,) de TeamClassifier. Devuelve (N,) números; 0 = todavía sin confirmar."""
        self.tracks = {i: t for i, t in self.tracks.items()
                       if frame_idx - t.last <= (MAX_LOST_S if t.hits >= self.confirm else 0.15) * self.fps}
        ids = np.zeros(len(xy), dtype=int)
        if self.tracks and len(xy):
            keys, tracks = list(self.tracks), list(self.tracks.values())
            gap = np.array([(frame_idx - t.last) / self.fps for t in tracks])[:, None]
            expected = np.array([t.pos for t in tracks]) + np.array([t.vel for t in tracks]) * np.minimum(gap, 0.5)
            dist = np.linalg.norm(expected[:, None] - xy[None], axis=2)
            diff = np.abs(np.array([t.side for t in tracks])[:, None] - sides[None])
            possible = (dist < np.minimum(BASE_REACH_M + REACH_SPEED * gap, MAX_REACH_M)) & (diff < MAX_SIDE_DIFF)
            cost = np.where(possible, dist + SIDE_COST_M * diff + LOST_COST_M * gap, 1e3)
            for a, b in zip(*linear_sum_assignment(cost)):
                if possible[a, b]:
                    self._move(tracks[a], frame_idx, xy[b], sides[b], distances[b])
                    ids[b] = keys[a]
        for b in np.flatnonzero(ids == 0):
            self.tracks[self.next_id] = _Track(np.array(xy[b], dtype=float), np.zeros(2), float(sides[b]),
                                               float(distances[b]), frame_idx)
            ids[b], self.next_id = self.next_id, self.next_id + 1
        return np.array([i if self.tracks[i].hits >= self.confirm else 0 for i in ids], dtype=int)

    def _move(self, t: _Track, frame_idx: int, xy: np.ndarray, side: float, distance: float) -> None:
        dt = (frame_idx - t.last) / self.fps
        if dt < 0.5:
            t.vel = t.vel + min(1.0, dt / 0.3) * ((xy - t.pos) / dt - t.vel)
            t.vel = t.vel * min(1.0, MAX_SPEED / max(float(np.linalg.norm(t.vel)), 1e-6))
        else:
            t.vel = np.zeros(2)
        t.pos = t.pos + 0.5 * (xy - t.pos) if dt < 0.1 else np.array(xy, dtype=float)
        weight = min(dt, 0.1) / SIDE_MEMORY_S
        t.side += weight * (side - t.side)
        t.distance += weight * (distance - t.distance)
        t.last, t.hits = frame_idx, t.hits + 1


def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Punto de contacto con el suelo: centro inferior del bbox."""
    if len(xyxy) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)
