import cv2
import numpy as np

from ultimate_cv.events.digits import ScoreSlots, locate_score
from ultimate_cv.events.scoreboard import read_slots


def _frame(top: int, bottom: int, clock: int, height=1080):
    """Un marcador inventado: dos filas con puesto fijo, puntos y un reloj debajo."""
    frame = np.full((1080, 1920, 3), 40, np.uint8)
    cv2.rectangle(frame, (80, 70), (420, 260), (255, 255, 255), -1)
    for text, x, y in (("3", 100, 120), (str(top), 340, 120), ("5", 100, 180), (str(bottom), 340, 180), (str(clock), 200, 245)):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 160), 5, cv2.LINE_AA)
    return cv2.resize(frame, (1920 * height // 1080, height))


def test_finds_the_points_of_an_unknown_scoreboard():
    points = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (4, 3), (5, 3)]
    slots = locate_score(_frame(a, b, 39 - 2 * i) for i, (a, b) in enumerate(np.repeat(points, 2, axis=0)))
    assert isinstance(slots, ScoreSlots)
    assert slots.first[1] < slots.second[1]
    assert read_slots(_frame(7, 4, 10), slots) == (7, 4, 1)
    assert read_slots(_frame(8, 4, 10, height=720), slots) == (8, 4, 2)
    assert read_slots(np.zeros((1080, 1920, 3), np.uint8), slots) is None


def test_video_without_scoreboard():
    rng = np.random.default_rng(0)
    assert locate_score(rng.integers(0, 255, (1080, 1920, 3), np.uint8) for _ in range(4)) is None
    assert read_slots(np.zeros((1080, 1920, 3), np.uint8), None) is None
