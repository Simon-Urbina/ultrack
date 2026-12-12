"""Máquina de estados de posesión: detecta pases, turnovers y goles.

Entrada por frame: posición del disco (m) y jugadores [{id, team, x, y}].
Un jugador "tiene" el disco si está a menos de POSSESSION_RADIUS_M durante
MIN_HOLD_FRAMES frames seguidos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ultimate_cv.config import ENDZONE_DEPTH_M, FIELD_LENGTH_M

POSSESSION_RADIUS_M = 1.5
MIN_HOLD_FRAMES = 3


@dataclass
class GameEvent:
    event_type: str                  # pass | turnover | goal
    team: str
    thrower_track_id: int
    receiver_track_id: int | None
    start_frame: int
    end_frame: int
    origin: tuple[float, float]
    dest: tuple[float, float]
    flight_time_sec: float
    throw_type: str | None = None

    @property
    def distance_meters(self) -> float:
        return math.dist(self.origin, self.dest)


@dataclass
class _Holder:
    track_id: int
    team: str
    since_frame: int
    pos: tuple[float, float]
    last_frame: int   # último frame en que se vio el disco con él


@dataclass
class PossessionStateMachine:
    fps: float
    attack_direction: dict[str, int] = field(default_factory=lambda: {"A": 1, "B": -1})
    _holder: _Holder | None = None
    _candidate: tuple[int, str, int] | None = None   # (track_id, team, frames_cerca)
    _release: tuple[int, tuple[float, float]] | None = None

    def reset(self) -> None:
        """En un corte no se sabe qué pasó entre las dos tomas: se olvida quién tenía el disco."""
        self._holder = self._candidate = self._release = None

    def holder_at(self, frame_idx: int) -> int | None:
        """Quién tiene el disco; None si está en el aire o hace más de un segundo que no se ve."""
        h = self._holder
        return h.track_id if h and self._release is None and frame_idx - h.last_frame <= self.fps else None

    def _in_attacking_endzone(self, team: str, x: float) -> bool:
        if self.attack_direction.get(team, 1) > 0:
            return x >= FIELD_LENGTH_M - ENDZONE_DEPTH_M
        return x <= ENDZONE_DEPTH_M

    def update(self, frame_idx: int, disc: tuple[float, float] | None, players: list[dict]) -> list[GameEvent]:
        events: list[GameEvent] = []
        if disc is None or not players:
            return events

        nearest = min(players, key=lambda p: math.dist((p["x"], p["y"]), disc))
        close = math.dist((nearest["x"], nearest["y"]), disc) <= POSSESSION_RADIUS_M

        if not close:
            if self._holder and self._release is None:
                self._release = (frame_idx, self._holder.pos)
            self._candidate = None
            return events

        pid, team = nearest["id"], nearest["team"]
        if self._holder and pid == self._holder.track_id:
            self._holder.pos, self._holder.last_frame = (nearest["x"], nearest["y"]), frame_idx
            self._release = None
            return events

        n = self._candidate[2] + 1 if self._candidate and self._candidate[0] == pid else 1
        self._candidate = (pid, team, n)
        if n < MIN_HOLD_FRAMES:
            return events

        new = _Holder(pid, team, frame_idx, (nearest["x"], nearest["y"]), frame_idx)
        if self._holder:
            rel_frame, origin = self._release or (frame_idx, self._holder.pos)
            same_team = team == self._holder.team
            kind = "pass" if same_team else "turnover"
            if same_team and self._in_attacking_endzone(team, new.pos[0]):
                kind = "goal"
            events.append(
                GameEvent(
                    event_type=kind,
                    team=self._holder.team,
                    thrower_track_id=self._holder.track_id,
                    receiver_track_id=pid if same_team else None,
                    start_frame=rel_frame,
                    end_frame=frame_idx,
                    origin=origin,
                    dest=new.pos,
                    flight_time_sec=(frame_idx - rel_frame) / self.fps,
                )
            )
        self._holder, self._candidate, self._release = new, None, None
        return events
