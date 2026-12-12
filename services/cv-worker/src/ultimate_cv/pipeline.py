"""Pipeline de video por streaming: nunca carga el video completo en RAM.

frames (generador) -> YOLO FP16 por lotes -> ByteTrack -> equipos HSV -> homografía
-> máquina de eventos -> COPY a PostgreSQL cada FLUSH_EVERY_FRAMES frames.
"""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from ultimate_cv.calibration.homography import near_field, project_points, to_json
from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.config import settings
from ultimate_cv.db import connection as db
from ultimate_cv.detectors.yolo import DISC_CLASSES, PERSON_CLASS, YoloDetector
from ultimate_cv.events.state_machine import PossessionStateMachine
from ultimate_cv.tracking.teams import TeamClassifier, torso_color
from ultimate_cv.tracking.tracker import PlayerTracker, foot_points

TEAM_FIT_FRAMES = 60
DISC_MARGIN_M = 20.0    # un disco en el aire se proyecta más lejos de lo que está, pero no tanto


def iter_batches(video_path: str, batch_size: int) -> Iterator[tuple[int, list[np.ndarray]]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    idx, batch = 0, []
    try:
        while True:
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


def process_video(video_path: str, title: str, projector: FieldProjector) -> int:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    detector = YoloDetector()
    tracker = PlayerTracker(fps)
    teams = TeamClassifier()
    team_samples: list[np.ndarray] = []
    sm = PossessionStateMachine(fps=fps)

    with db.connect() as conn:
        match_id = db.create_match(conn, title, video_path, fps, to_json(projector.fixed) if projector.fixed is not None else None)
        buffer, events = [], []
        try:
            for start, frames in iter_batches(video_path, settings.batch_size):
                for offset, (frame, det) in enumerate(zip(frames, detector.detect_batch(frames))):
                    fidx = start + offset
                    person = det.class_id == PERSON_CLASS
                    tracked = tracker.update(type(det)(det.xyxy[person], det.confidence[person], det.class_id[person]))

                    colors = np.array([torso_color(frame, b) for b in tracked.xyxy]) if len(tracked) else np.empty((0, 3))
                    if teams.km is None:
                        team_samples.extend(colors)
                        if fidx >= TEAM_FIT_FRAMES and len(team_samples) >= 20:
                            teams.fit(np.array(team_samples))
                    labels = teams.predict(colors)

                    homography = projector.at(fidx)
                    if homography is None:  # sin ubicar en la cancha (otra cámara, repetición): no hay metros
                        buffer.append((fidx, round(fidx / fps, 3), None, None, [], None))
                        continue
                    pos = project_points(homography, foot_points(tracked.xyxy))
                    players = [
                        {"id": int(t), "team": lab, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2)}
                        for t, lab, p in zip(tracked.tracker_id, labels, pos)
                    ]

                    disc_mask = np.isin(det.class_id, DISC_CLASSES)
                    disc = None
                    if disc_mask.any():
                        best = det.xyxy[disc_mask][det.confidence[disc_mask].argmax()]
                        c = np.array([[(best[0] + best[2]) / 2, (best[1] + best[3]) / 2]])
                        xy = project_points(homography, c)
                        if near_field(xy, DISC_MARGIN_M)[0]:
                            disc = tuple(float(v) for v in xy[0])

                    events.extend(sm.update(fidx, disc, players))
                    buffer.append((fidx, round(fidx / fps, 3), *(disc or (None, None)), players,
                                   None if projector.fixed is not None else homography.tolist()))

                if len(buffer) >= settings.flush_every_frames:
                    db.copy_tracking_frames(conn, match_id, buffer)
                    db.insert_events(conn, match_id, events)
                    buffer, events = [], []
            db.copy_tracking_frames(conn, match_id, buffer)
            db.insert_events(conn, match_id, events)
            db.set_status(conn, match_id, "done")
        except Exception:
            db.set_status(conn, match_id, "error")
            raise
    return match_id
