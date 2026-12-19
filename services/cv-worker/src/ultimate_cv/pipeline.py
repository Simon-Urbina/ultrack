"""Pipeline de video por streaming: nunca carga el video completo en RAM.

frames (generador) -> YOLO FP16 por lotes -> homografía -> solo quienes están en la cancha -> equipos HSV
-> seguimiento en metros -> máquina de eventos -> COPY a PostgreSQL cada FLUSH_EVERY_FRAMES frames.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Literal

import cv2
import numpy as np

from ultimate_cv.calibration.homography import near_field, project_points, to_json
from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.config import FIELDS, Field, settings
from ultimate_cv.db import connection as db
from ultimate_cv.detectors.yolo import DISC_CLASSES, PERSON_CLASS, Detections, YoloDetector
from ultimate_cv.events.calls import CallTracker, read_call
from ultimate_cv.events.scoreboard import (GAME_TO, HALF_CAP_SEC, Score, ScoreTracker, corrected_goal, find_reader,
                                           read_game_to, read_receiver, winning_point)
from ultimate_cv.events.scoreboard import read_score as read_ultiworld
from ultimate_cv.events.state_machine import GameEvent, PossessionStateMachine
from ultimate_cv.tracking.teams import TeamClassifier, torso_color
from ultimate_cv.tracking.tracker import PlayerTracker, foot_points

TEAM_FRAMES = 60        # repartidos por todo el video
TEAM_MIN_SAMPLES = 20
ATTACK = {"right": {"A": 1, "B": -1}, "left": {"A": -1, "B": 1}, None: {}}  # A es el de camiseta más clara
SCORE_EVERY_SEC = 0.5
DISC_MARGIN_M = 20.0    # un disco en el aire se proyecta más lejos de lo que está, pero no tanto


def iter_batches(video_path: str, batch_size: int, first: int = 0,
                 last: int | None = None) -> Iterator[tuple[int, list[np.ndarray]]]:
    """Frames desde first hasta last (sin incluirlo), con su número real en el video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    idx, batch = first, []
    try:
        for _ in range(first):  # más lento que saltar, pero exacto: la cámara y la cancha van por número de frame
            cap.grab()
        while last is None or idx + len(batch) < last:
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
            if len(batch) == batch_size:
                yield idx, batch
                idx += len(batch)
                batch = []
        if batch:
            yield idx, batch
    finally:
        cap.release()


def people_in_field(frame: np.ndarray, det: Detections, homography: np.ndarray,
                    field: Field = FIELDS["wfdf"]) -> tuple[np.ndarray, np.ndarray]:
    """Posición en metros y color de camiseta de quienes pisan la cancha. Fuera quedan banca y público."""
    # Si el borde inferior corta a la persona, no se le ven los pies y la posición sería falsa.
    boxes = det.xyxy[(det.class_id == PERSON_CLASS) & (det.xyxy[:, 3] < frame.shape[0] - 3)]
    pos = project_points(homography, foot_points(boxes))
    inside = near_field(pos, 0.0, field)
    return pos[inside], np.array([torso_color(frame, b) for b in boxes[inside]]).reshape(-1, 3)


def disc_ground(det: Detections, homography: np.ndarray) -> np.ndarray | None:
    """Dónde está el disco sobre la cancha (m). Si está en la mano de alguien, en sus pies: el disco va a la altura de la mano
    y, proyectado al suelo, cae varios metros detrás del jugador, lejos del radio de posesión."""
    discs = np.isin(det.class_id, DISC_CLASSES)
    if not discs.any():
        return None
    d = det.xyxy[discs][det.confidence[discs].argmax()]
    cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    b = det.xyxy[det.class_id == PERSON_CLASS]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    # El brazo estirado sale media caja hacia el lado; un lanzamiento por encima, un poco sobre la cabeza.
    holding = (cx >= b[:, 0] - w / 2) & (cx <= b[:, 2] + w / 2) & (cy >= b[:, 1] - h / 5) & (cy <= b[:, 3])
    if holding.any():
        k = np.flatnonzero(holding)[np.abs((b[holding, 0] + b[holding, 2]) / 2 - cx).argmin()]
        return project_points(homography, foot_points(b[k:k + 1]))[0]
    return project_points(homography, np.array([[cx, cy]]))[0]


def fit_teams(video_path: str, detect: Callable[[list[np.ndarray]], list[Detections]], projector: FieldProjector,
              first: int = 0, last: int | None = None) -> TeamClassifier:
    """Aprende los dos colores de camiseta antes de procesar, para saber los equipos desde el primer frame."""
    teams, samples = TeamClassifier(), []
    cap = cv2.VideoCapture(video_path)
    try:
        for k in np.linspace(first, (last or cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, TEAM_FRAMES).astype(int):
            homography = projector.at(int(k))
            if homography is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, frame = cap.read()
            if ok:
                samples.extend(people_in_field(frame, detect([frame])[0], homography, projector.size)[1])
    finally:
        cap.release()
    if len(samples) >= TEAM_MIN_SAMPLES:
        teams.fit(np.array(samples))
    return teams


def scoring_team(change: tuple[Score | None, Score], light_score: Literal["left", "right"] | None) -> str | None:
    """Equipo que sumó un punto; None si no se sabe cuál es cuál o si el marcador saltó más de un punto."""
    before, now = change
    if before is None or light_score is None or now.total - before.total != 1:
        return None
    return "A" if (now.left > before.left) == (light_score == "left") else "B"


def fix_goal(conn, match_id: int, saved: list[GameEvent], pending: list[GameEvent], loser: str, winner: str | None) -> None:
    """El marcador corrigió un punto: el último gol de loser pasa a winner, o deja de ser gol (pase si lo hubo, nada si no)."""
    goal = next((e for e in reversed(saved + pending) if e.event_type == "goal" and e.team == loser), None)
    if goal is None:
        return
    if not any(e is goal for e in pending):
        db.fix_goal(conn, match_id, goal.start_frame, loser, winner)
    if winner:
        goal.team = winner
        return
    saved[:] = [e for e in saved if e is not goal]
    if goal.thrower_track_id is not None:
        goal.event_type = "pass"
    else:
        pending[:] = [e for e in pending if e is not goal]


def process_video(video_path: str, title: str, projector: FieldProjector,
                  light_team: str | None = None, dark_team: str | None = None,
                  light_attacks: Literal["left", "right"] | None = None,
                  light_score: Literal["left", "right"] | None = None,
                  start_sec: float = 0.0, end_sec: float | None = None) -> int:
    """light_team y dark_team: nombres de los equipos de camiseta más clara y más oscura.

    light_attacks: hacia dónde ataca el de camiseta clara en el primer punto. Sin eso no se sabe si un pase avanza o es gol.
    light_score: lado del marcador de la transmisión donde está ("left" también es arriba). Con eso se suman los goles que no se vieron.
    start_sec y end_sec: parte del video con el partido, si antes o después hay resúmenes u otro partido.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    first, last = round(start_sec * fps), None if end_sec is None else round(end_sec * fps)

    detector = YoloDetector()
    tracker = PlayerTracker(fps)
    teams = fit_teams(video_path, detector.detect_batch, projector, first, last)
    sm = PossessionStateMachine(fps=fps, attack_direction=ATTACK[light_attacks], field_size=projector.size)
    read_score, shows_period = find_reader(video_path) if light_attacks or light_score else (lambda frame: None, True)
    # shortcut: el límite del medio tiempo se cuenta en tiempo de video desde start_sec; falla si la transmisión se salta minutos.
    scoreboard = ScoreTracker(fps, None if shows_period else first + round(HALF_CAP_SEC * fps))
    score_step = max(1, round(SCORE_EVERY_SEC * fps))
    quarters = shows_period and read_score is not read_ultiworld  # la UFA juega por reloj: no hay punto que gane
    game_to = None if quarters else GAME_TO
    calls, receiver = CallTracker(fps), None
    sides = [(first, light_attacks)] if light_attacks else []

    with db.connect() as conn:
        match_id = db.create_match(conn, title, video_path, fps, to_json(projector.fixed) if projector.fixed is not None else None,
                                   light_team, dark_team, projector.field_type)
        buffer, events, saved_goals, fidx = [], [], [], first
        try:
            for start, frames in iter_batches(video_path, settings.batch_size, first, last):
                for offset, (frame, det) in enumerate(zip(frames, detector.detect_batch(frames))):
                    fidx = start + offset
                    if projector.is_cut(fidx):
                        tracker.reset()
                        sm.reset()
                    if fidx % score_step == 0:
                        raw = read_score(frame)
                        reading = scoreboard.known_half(raw)
                        if change := scoreboard.update(fidx, reading):
                            direction = {t: -d if scoreboard.flipped else d for t, d in ATTACK[light_attacks].items()}
                            events.extend(sm.score_changed(fidx, scoring_team(change, light_score), direction))
                            if fix := corrected_goal(change, light_score):
                                fix_goal(conn, match_id, saved_goals, events, *fix)
                        elif reading and reading == scoreboard.score:
                            sm.score_unchanged(fidx)
                        at_start = scoreboard.score is None and reading and reading.total == 0
                        if light_score and read_score is read_ultiworld and (at_start or (reading and reading == scoreboard.score)):
                            side = read_receiver(frame)
                            if side and side != receiver:
                                receiver = side
                                sm.receiving("A" if side == light_score else "B")
                        if raw and raw.half == 0 and read_score is read_ultiworld and reading:
                            target = read_game_to(frame)
                            game_to = target if target and target > max(reading[:2]) else game_to
                        if call := calls.update(fidx, read_call(frame)):
                            events.append(GameEvent(call, None, None, None, fidx, fidx))
                    if sides and sm.attack_direction != ATTACK[sides[-1][1]]:  # lo cambia el marcador o un gol visto
                        sides.append((fidx, "right" if sm.attack_direction["A"] > 0 else "left"))
                    homography = projector.at(fidx)
                    if homography is None:  # sin ubicar en la cancha (otra cámara, repetición): no hay metros
                        buffer.append((fidx, round(fidx / fps, 3), None, None, [], None))
                        continue
                    pos, colors = people_in_field(frame, det, homography, projector.size)
                    players = [
                        {"id": int(t), "team": teams.label(tracker.side(t)), "x": round(float(p[0]), 2), "y": round(float(p[1]), 2)}
                        for t, p in zip(tracker.update(fidx, pos, teams.side(colors), teams.distance(colors)), pos)
                        if t and tracker.is_player(t)
                    ]

                    disc = None
                    if (xy := disc_ground(det, homography)) is not None and near_field(xy[None], DISC_MARGIN_M, projector.size)[0]:
                        disc = tuple(float(v) for v in xy)

                    events.extend(sm.update(fidx, disc, players))
                    for p in players:
                        if p["id"] == sm.holder_at(fidx):
                            p["has_disc"] = True
                    buffer.append((fidx, round(fidx / fps, 3), *(disc or (None, None)), players,
                                   None if projector.fixed is not None else homography.tolist()))

                if len(buffer) >= settings.flush_every_frames:
                    db.copy_tracking_frames(conn, match_id, buffer)
                    buffer = []
                    if not sm.awaiting_score:
                        db.insert_events(conn, match_id, events)
                        saved_goals += [e for e in events if e.event_type == "goal"]
                        events = []
            if not sm.awaiting_score and (team := winning_point(scoreboard.score, game_to, light_score)):
                events.append(GameEvent("goal", team, None, None, fidx, fidx))
            db.copy_tracking_frames(conn, match_id, buffer)
            db.insert_events(conn, match_id, events)
            if sides:
                db.set_sides(conn, match_id, sides)
            db.set_status(conn, match_id, "done")
        except Exception:
            db.set_status(conn, match_id, "error")
            raise
    return match_id
