import numpy as np

from ultimate_cv.detectors.yolo import Detections
from ultimate_cv.tracking.tracker import PlayerTracker


def test_players_keep_their_id_while_moving():
    tracker = PlayerTracker(fps=30)
    for i in range(10):
        boxes = np.array([[100 + 3 * i, 200, 140 + 3 * i, 300], [600 - 3 * i, 220, 640 - 3 * i, 320]], dtype=np.float32)
        out = tracker.update(Detections(xyxy=boxes, confidence=np.array([0.9, 0.8], dtype=np.float32),
                                        class_id=np.zeros(2, dtype=int)))
        if i == 1:
            first = dict(zip(out.tracker_id.tolist(), out.xyxy[:, 0] < 400))
    assert len(first) == 2
    assert dict(zip(out.tracker_id.tolist(), out.xyxy[:, 0] < 400)) == first
