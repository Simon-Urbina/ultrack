import cv2
import numpy as np

from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.detectors.yolo import Detections
from ultimate_cv.pipeline import disc_ground, fit_teams, iter_batches, people_in_field

YELLOW, NAVY, RED = (0, 200, 230), (90, 30, 20), (0, 0, 220)  # BGR
# 1 m = 10 px, con la cancha empezando en (100, 100)
TO_FIELD = np.array([[0.1, 0, -10], [0, 0.1, -10], [0, 0, 1]])


def _scene():
    """Dos por equipo en la cancha, uno en la banca y otro cortado por el borde inferior."""
    frame = np.full((480, 1200, 3), (60, 150, 170), np.uint8)
    feet = [(300, 200, YELLOW), (700, 250, YELLOW), (400, 300, NAVY), (900, 350, NAVY), (600, 60, RED), (500, 479, RED)]
    boxes = np.array([[x - 10, y - 50, x + 10, y] for x, y, _ in feet], dtype=np.float32)
    for (x1, y1, x2, y2), (_, _, color) in zip(boxes.astype(int), feet):
        cv2.rectangle(frame, (int(x1), int(max(y1, 0))), (int(x2), int(y2)), color, -1)
    return frame, Detections(boxes, np.full(6, 0.9, np.float32), np.zeros(6, dtype=int))


def test_only_people_on_the_field_count():
    frame, det = _scene()
    pos, colors = people_in_field(frame, det, TO_FIELD)
    assert np.allclose(pos, [[20, 10], [60, 15], [30, 20], [80, 25]]) and len(colors) == 4
    empty = Detections(np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, int))
    assert [len(v) for v in people_in_field(frame, empty, TO_FIELD)] == [0, 0]


def test_teams_are_known_before_processing(tmp_path):
    frame, det = _scene()
    video = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1200, 480))
    for _ in range(90):
        out.write(frame)
    out.release()
    teams = fit_teams(str(video), lambda frames: [det] * len(frames), FieldProjector(fixed=TO_FIELD))
    labels = [teams.label(s) for s in teams.side(people_in_field(frame, det, TO_FIELD)[1])]
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_scoring_team_depends_on_the_side_of_the_scoreboard():
    from ultimate_cv.events.scoreboard import Score
    from ultimate_cv.pipeline import scoring_team

    change = Score(3, 2, 1), Score(4, 2, 1)
    assert scoring_team(change, "left") == "A" and scoring_team(change, "right") == "B"
    assert scoring_team(change, None) is None
    assert scoring_team((None, Score(4, 2, 1)), "left") is None
    assert scoring_team((Score(3, 2, 1), Score(4, 3, 1)), "left") is None


def test_iter_batches_keeps_real_frame_numbers_inside_a_range(tmp_path):
    path = str(tmp_path / "v.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 64))
    for i in range(30):
        out.write(np.full((64, 64, 3), i * 8, np.uint8))
    out.release()
    got = [(start + k, round(float(f.mean()) / 8)) for start, fs in iter_batches(path, 4, 7, 18) for k, f in enumerate(fs)]
    assert got == [(i, i) for i in range(7, 18)]
    assert sum(len(fs) for _, fs in iter_batches(path, 4)) == 30


def test_a_corrected_scoreboard_moves_or_removes_the_last_goal(monkeypatch):
    from ultimate_cv import pipeline
    from ultimate_cv.events.state_machine import GameEvent

    calls = []
    monkeypatch.setattr(pipeline.db, "fix_goal", lambda conn, match_id, *args: calls.append(args))
    saved = [GameEvent("goal", "A", None, None, 100, 100), GameEvent("goal", "A", None, None, 200, 200)]
    seen = GameEvent("goal", "B", 7, 8, 300, 310)
    pending = [GameEvent("pass", "B", 7, 8, 250, 260), seen]

    pipeline.fix_goal(None, 1, saved, pending, "A", "B")  # ya guardado: se cambia en la base
    assert calls == [(200, "A", "B")] and saved[1].team == "B"
    pipeline.fix_goal(None, 1, saved, pending, "B", None)  # visto y sin guardar: queda como pase
    assert len(calls) == 1 and seen.event_type == "pass" and seen in pending
    pipeline.fix_goal(None, 1, saved, pending, "B", None)  # solo del marcador, guardado: se borra
    assert calls[-1] == (200, "B", None) and saved == [GameEvent("goal", "A", None, None, 100, 100)]
    pipeline.fix_goal(None, 1, [], [], "A", None)  # no hay gol que corregir
    assert len(calls) == 2


def test_a_held_disc_sits_at_the_feet_of_whoever_holds_it():
    person, disc = [100, 100, 140, 200], [148, 140, 156, 146]  # disco al lado de la mano, a media altura
    det = Detections(np.array([person, disc], float), np.array([0.9, 0.6]), np.array([0, 29]))
    assert np.allclose(disc_ground(det, np.eye(3)), [120, 200])
    flying = Detections(np.array([person, [300, 50, 308, 56]], float), np.array([0.9, 0.6]), np.array([0, 29]))
    assert np.allclose(disc_ground(flying, np.eye(3)), [304, 53])
    assert disc_ground(Detections(np.array([person], float), np.array([0.9]), np.array([0])), np.eye(3)) is None
