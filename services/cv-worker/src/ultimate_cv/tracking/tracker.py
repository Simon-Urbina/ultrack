"""Tracking multiobjeto de jugadores con ByteTrack (supervision)."""
from __future__ import annotations

import numpy as np
import supervision as sv

from ultimate_cv.detectors.yolo import Detections


class PlayerTracker:
    def __init__(self, fps: float):
        self.tracker = sv.ByteTrack(frame_rate=int(round(fps)))

    def update(self, det: Detections) -> sv.Detections:
        d = sv.Detections(xyxy=det.xyxy, confidence=det.confidence, class_id=det.class_id)
        return self.tracker.update_with_detections(d)


def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Punto de contacto con el suelo: centro inferior del bbox."""
    if len(xyxy) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)
