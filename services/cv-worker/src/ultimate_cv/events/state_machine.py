"""Máquina de estados de posesión: detecta pases, turnovers, goles y pulls.

Entrada por frame: posición del disco (m) y jugadores [{id, team, x, y}].
Un jugador "tiene" el disco si está a menos de POSSESSION_RADIUS_M durante
MIN_HOLD_FRAMES frames seguidos (RIVAL_HOLD_SEC si es del equipo contrario).

Tras un gol los equipos cambian de lado y saca (pull) el que anotó. Hasta que el rival tenga el disco no hay juego:
lo que pase antes es gente llevándolo a la línea.

Si la transmisión tiene marcador, manda él (`score_changed`): dice hacia dónde ataca cada uno,
qué goles no se vieron y cuáles no valieron.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ultimate_cv.config import FIELDS, Field

POSSESSION_RADIUS_M = 1.5
MIN_HOLD_FRAMES = 3
# El marcador defiende pegado al que lanza: el disco salta entre los dos. Un rival solo se queda con el disco si lo tiene
# este tiempo seguido; quien intercepta o recoge del suelo lo sostiene más.
RIVAL_HOLD_SEC = 1.0
GOAL_TO_SCORE_SEC = 30.0  # el marcador tarda unos segundos en sumar el gol
PULL_MIN_M = 25.0  # menos que esto es alguien pasándole el disco al rival con la mano


@dataclass
class GameEvent:
    event_type: str                  # pass | turnover | goal | pull, o un aviso de la transmisión (calls.py)
    team: str | None                 # None en los avisos
    thrower_track_id: int | None     # None en un gol que solo se sabe por el marcador
    receiver_track_id: int | None
    start_frame: int
    end_frame: int
    origin: tuple[float, float] | None = None
    dest: tuple[float, float] | None = None
    flight_time_sec: float | None = None
    throw_type: str | None = None
    yards_gained_m: float | None = None  # avance hacia la endzone rival; None si no se sabe hacia dónde ataca

    @property
    def distance_meters(self) -> float | None:
        if self.origin is None or self.dest is None:
            return None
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
    # shortcut: sin marcador solo cambia al detectar un gol; un gol perdido, uno falso o el medio tiempo la dejan al revés.
    attack_direction: dict[str, int] = field(default_factory=dict)  # 1 = hacia x = 100; vacío = no se sabe
    field_size: Field = FIELDS["wfdf"]
    _holder: _Holder | None = None
    _candidate: tuple[int, str, int] | None = None   # (track_id, team, frames_cerca)
    _release: tuple[int, tuple[float, float]] | None = None
    _pulling: str | None = None  # quien anotó y todavía no ha sacado
    _unconfirmed: GameEvent | None = None  # gol visto que el marcador todavía no suma
    _last_goal: int | None = None  # frame del último gol visto
    _last_scorer: str | None = None
    _has_scoreboard: bool = False

    def reset(self) -> None:
        """En un corte no se sabe qué pasó entre las dos tomas: se olvida quién tenía el disco."""
        self._holder = self._candidate = self._release = None

    def score_changed(self, frame_idx: int, scorer: str | None, attack_direction: dict[str, int]) -> list[GameEvent]:
        """El marcador sumó un punto (scorer es None si no se sabe de quién, o en la primera lectura)."""
        self._has_scoreboard = True
        self.attack_direction = attack_direction
        goal, self._unconfirmed = self._unconfirmed, None
        late = goal and frame_idx - goal.end_frame > GOAL_TO_SCORE_SEC * self.fps  # el marcador no se vio: este punto es otro
        if goal and (late or scorer and goal.team != scorer):  # o el punto fue del otro equipo
            goal.event_type, self._last_goal = "pass", None
        if scorer is None or (self._last_goal is not None and frame_idx - self._last_goal <= GOAL_TO_SCORE_SEC * self.fps):
            return []
        self.reset()
        self._pulling = scorer
        return [GameEvent("goal", scorer, None, None, frame_idx, frame_idx)]

    def receiving(self, team: str) -> None:
        """El marcador señala que este equipo recibe el pull: abre el partido, la segunda parte o un punto."""
        if not (self._holder and self._holder.team == team):  # si ya lo tiene, el pull ya pasó
            self._pulling = "B" if team == "A" else "A"

    @property
    def awaiting_score(self) -> bool:
        """Hay un gol visto que todavía puede quedar en un simple pase."""
        return self._unconfirmed is not None

    def score_unchanged(self, frame_idx: int) -> None:
        """El marcador sigue en pantalla con los mismos puntos: un gol que no sumó a tiempo no valió."""
        goal = self._unconfirmed
        if goal and frame_idx - goal.end_frame > GOAL_TO_SCORE_SEC * self.fps:
            goal.event_type = "pass"
            self._unconfirmed = self._last_goal = self._pulling = None

    def holder_at(self, frame_idx: int) -> int | None:
        """Quién tiene el disco; None si está en el aire o hace más de un segundo que no se ve."""
        h = self._holder
        return h.track_id if h and self._release is None and frame_idx - h.last_frame <= self.fps else None

    def _in_attacking_endzone(self, team: str, x: float) -> bool:
        direction = self.attack_direction.get(team)
        if direction is None:
            return False
        return x >= self.field_size.length - self.field_size.endzone if direction > 0 else x <= self.field_size.endzone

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
            self._release = self._candidate = None  # "seguidos": si vuelve a quien lo tenía, el otro empieza de cero
            return events

        n = self._candidate[2] + 1 if self._candidate and self._candidate[0] == pid else 1
        self._candidate = (pid, team, n)
        rival = self._holder is not None and team != self._holder.team
        if n < (max(MIN_HOLD_FRAMES, round(RIVAL_HOLD_SEC * self.fps)) if rival else MIN_HOLD_FRAMES):
            return events

        new = _Holder(pid, team, frame_idx, (nearest["x"], nearest["y"]), frame_idx)
        if self._holder:
            rel_frame, origin = self._release or (frame_idx, self._holder.pos)
            same_team = team == self._holder.team
            if self._pulling:
                pulled = self._holder.team == self._pulling and not same_team and math.dist(origin, new.pos) >= PULL_MIN_M
                kind = "pull" if pulled else None
            elif same_team:
                # Segundos después de un gol no hay otro: es el disco que sigue en la endzone tras un roce del rival.
                recent = (self._last_goal is not None and team == self._last_scorer
                          and frame_idx - self._last_goal <= GOAL_TO_SCORE_SEC * self.fps)
                kind = "goal" if self._in_attacking_endzone(team, new.pos[0]) and not recent else "pass"
            else:
                kind = "turnover"
            if kind:
                direction = self.attack_direction.get(self._holder.team)
                events.append(
                    GameEvent(
                        event_type=kind,
                        team=self._holder.team,
                        thrower_track_id=self._holder.track_id,
                        receiver_track_id=None if kind == "turnover" else pid,
                        start_frame=rel_frame,
                        end_frame=frame_idx,
                        origin=origin,
                        dest=new.pos,
                        flight_time_sec=(frame_idx - rel_frame) / self.fps,
                        yards_gained_m=None if direction is None else (new.pos[0] - origin[0]) * direction,
                    )
                )
            if kind == "goal":
                self._pulling, self._last_goal, self._last_scorer = team, frame_idx, team
                if self._has_scoreboard:
                    self._unconfirmed = events[-1]
                else:
                    self.attack_direction = {t: -d for t, d in self.attack_direction.items()}
                self.reset()
                return events
        if team != self._pulling:
            self._pulling = None
        self._holder, self._candidate, self._release = new, None, None
        return events
