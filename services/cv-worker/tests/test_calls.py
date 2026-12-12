import cv2
import numpy as np

from ultimate_cv.events.calls import _TEMPLATES, BANNER, CALLS, CallTracker, read_call


def _frame(call: str, width: int, height: int):
    x0, y0, x1, y1 = BANNER
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[y0 - 6:y1 + 6, x0 - 10:x1 + 10] = (40, 40, 180)
    text = cv2.resize(_TEMPLATES[CALLS.index(call)].astype(np.uint8) * 255, (width, height)) > 127
    frame[y0 + 1:y0 + 1 + height, x0 + 60:x0 + 60 + width][text] = 255
    return frame


def test_reads_every_call_in_both_sizes():
    for call in CALLS:
        assert read_call(_frame(call, 100, 18)) == call
        assert read_call(_frame(call, 80, 15)) == call
    assert read_call(np.zeros((1080, 1920, 3), np.uint8)) is None
    assert read_call(np.full((1080, 1920, 3), (40, 40, 180), np.uint8)) is None  # rojo sin letras


def test_each_call_counts_once():
    t = CallTracker(fps=10)
    seen = [t.update(f, c) for f, c in ((0, "foul"), (5, "foul"), (10, None), (20, "foul"), (25, "pick"), (300, "pick"))]
    assert seen == ["foul", None, None, None, "pick", "pick"]
