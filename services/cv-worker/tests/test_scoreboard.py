import numpy as np

import cv2

from ultimate_cv.events.scoreboard import (ARROW_BOXES, CLOCK_BOX, DIGITS, LEFT_BOX, PERIOD_BOX, PERIODS, RIGHT_BOX, Score, ScoreTracker,
                                           corrected_goal, read_game_to, read_receiver, read_score, winning_point)


def _frame(left: str, right: str, half: int, dark_text=False):
    """Dibuja el marcador con las mismas plantillas, en el sitio donde sale en la transmisión."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for text, (x0, y0, x1, y1) in ((left, LEFT_BOX), (right, RIGHT_BOX)):
        ink, paper = (20, 200) if dark_text else (240, 60)
        box = np.full((y1 - y0, x1 - x0), paper, np.uint8)
        x = (box.shape[1] - 36 * len(text)) // 2
        for ch in text:
            glyph = DIGITS[int(ch)]
            glyph = glyph[:, glyph.any(axis=0)]
            box[4:50, x:x + glyph.shape[1]][glyph] = ink
            x += 38
        frame[y0:y1, x0:x1] = box[..., None]
    x0, y0, x1, y1 = PERIOD_BOX
    frame[y0:y1, x0:x1] = np.where(PERIODS[half - 1], 0, 255)[..., None]
    return frame


def test_reads_points_and_half_with_light_or_dark_text():
    assert read_score(_frame("7", "0", 1)) == (7, 0, 1)
    assert read_score(_frame("13", "9", 2, dark_text=True)) == (13, 9, 2)
    assert read_score(np.zeros((1080, 1920, 3), np.uint8)) is None
    assert read_score(np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)) is None


def test_a_notice_over_the_clock_keeps_the_half():
    frame = _frame("13", "12", 2)
    x0, y0, x1, y1 = CLOCK_BOX
    frame[y0:y1, x0:x1] = 255
    frame[y0 + 12:y1 - 12, x0 + 40:x1 - 40:2] = 0  # GAME TO 14
    notice = read_score(frame)
    assert notice == (13, 12, 0)
    t = ScoreTracker(fps=10)
    assert t.known_half(notice).half == 2 and t.known_half(Score(7, 5, 0)).half == 1 and t.known_half(None) is None
    _play(t, 0, 21, Score(12, 12, 2))
    assert _play(t, 300, 3, t.known_half(notice)) == [((12, 12, 2), (13, 12, 2))]
    assert t.known_half(Score(13, 17, 0)) is None and t.known_half(Score(9, 9, 0)) is None  # otro partido


def _play(tracker, start, seconds, score):
    changes = [tracker.update(f, score) for f in range(start, start + seconds * 10 + 1)]
    return [c for c in changes if c]


def test_old_scores_in_a_replay_do_not_count():
    t = ScoreTracker(fps=10)
    assert _play(t, 0, 21, Score(5, 5, 1)) == [(None, (5, 5, 1))]
    assert _play(t, 300, 8, Score(2, 1, 1)) == []  # resumen
    assert _play(t, 400, 3, Score(6, 5, 1)) == [((5, 5, 1), (6, 5, 1))]


def test_sides_flip_with_each_point_and_reverse_at_half_time():
    t = ScoreTracker(fps=10)
    _play(t, 0, 21, Score(0, 0, 1))
    assert not t.flipped
    _play(t, 300, 3, Score(1, 0, 1))
    assert t.flipped
    _play(t, 400, 3, Score(1, 1, 1))
    assert not t.flipped
    # La segunda parte empieza al contrario que el partido, sin importar cuántos puntos hubo
    _play(t, 500, 3, Score(1, 1, 2))
    assert t.flipped
    _play(t, 600, 3, Score(2, 1, 2))
    assert not t.flipped


def test_arrow_marks_who_receives():
    frame = _frame("0", "0", 1)
    assert read_receiver(frame) is None
    x0, y0, x1, y1 = ARROW_BOXES["right"]
    frame[y0:y1, x0:x1] = 255
    assert read_receiver(frame) == "right"


def test_each_ufa_quarter_starts_the_other_way_round_than_the_one_before():
    t = ScoreTracker(fps=10)
    _play(t, 0, 21, Score(0, 0, 1))
    _play(t, 300, 3, Score(1, 0, 1))
    _play(t, 400, 3, Score(1, 1, 2))  # el 2.º cuarto empieza al revés que el 1.º
    assert t.flipped
    _play(t, 500, 3, Score(2, 1, 2))
    _play(t, 600, 3, Score(3, 1, 2))
    assert t.flipped
    _play(t, 700, 3, Score(3, 1, 3))  # y el 3.º al revés que el 2.º, aunque en él hubo dos puntos
    assert not t.flipped
    _play(t, 800, 3, Score(3, 2, 4))
    assert t.flipped


def test_half_time_by_the_clock():
    """Pasado el límite, el punto en juego termina y el medio tiempo llega con uno más que el mejor (WFDF A4.4)."""
    t = ScoreTracker(fps=10, half_cap_frame=1000)
    _play(t, 0, 21, Score(6, 4, 1))  # con un número par de puntos, los lados son los del comienzo
    assert t.known_half(Score(7, 4, 1)).half == 1  # antes del límite, 7 todavía no es medio tiempo
    _play(t, 1000, 3, Score(6, 5, 1))  # el punto que se jugaba: ahora el medio tiempo es a 7
    assert t.known_half(Score(6, 6, 1)).half == 1
    assert _play(t, 1200, 3, t.known_half(Score(7, 5, 1))) == [((6, 5, 1), (7, 5, 2))]
    assert t.flipped  # la segunda parte empieza al revés que el partido


def test_without_a_clock_limit_half_time_is_at_8():
    t = ScoreTracker(fps=10)
    _play(t, 0, 21, Score(6, 4, 1))
    _play(t, 100000, 3, Score(6, 5, 1))
    assert t.known_half(Score(7, 5, 1)).half == 1


def test_game_to_notice():
    frame = _frame("13", "12", 2)
    x0, y0, x1, y1 = CLOCK_BOX
    frame[y0:y1, x0:x1] = 255
    cv2.putText(frame, "GAME TO 14", (x0 + 8, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
    assert read_game_to(frame) == 14
    assert read_game_to(np.zeros((1080, 1920, 3), np.uint8)) is None


def test_the_winning_point_the_broadcast_did_not_show():
    assert winning_point(Score(13, 12, 2), 14, "left") == "A"
    assert winning_point(Score(13, 12, 2), 14, "right") == "B"
    assert winning_point(Score(12, 14, 2), 15, "left") == "B"
    assert winning_point(Score(14, 12, 2), 14, "left") is None  # ya lo mostró
    assert winning_point(Score(12, 11, 2), 15, "left") is None  # el partido no había terminado
    assert winning_point(Score(14, 14, 2), 15, "left") is None  # punto universal: no se sabe
    assert winning_point(None, 15, "left") is None and winning_point(Score(14, 3, 2), None, "left") is None


def test_a_point_the_scoreboard_takes_back():
    assert corrected_goal((Score(5, 4, 1), Score(4, 5, 1)), "left") == ("A", "B")  # era del otro
    assert corrected_goal((Score(5, 4, 1), Score(5, 3, 1)), "left") == ("B", None)  # no valió
    assert corrected_goal((Score(5, 4, 1), Score(5, 3, 1)), "right") == ("A", None)
    assert corrected_goal((Score(5, 4, 1), Score(6, 4, 1)), "left") is None  # un punto normal
    assert corrected_goal((Score(9, 8, 2), Score(5, 5, 1)), "left") is None  # un resumen
    assert corrected_goal((None, Score(5, 5, 1)), "left") is None and corrected_goal((Score(5, 4, 1), Score(4, 4, 1)), None) is None
