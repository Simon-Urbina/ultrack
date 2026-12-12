import numpy as np

from ultimate_cv.events.scoreboard import (ARROW_BOXES, DIGITS, LEFT_BOX, PERIOD_BOX, PERIODS, RIGHT_BOX, Score, ScoreTracker,
                                           read_receiver, read_score)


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
