"""Detector de jugadores y disco con Ultralytics YOLO en FP16."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ultimate_cv.config import settings

# Clases COCO (los pesos propios se traducen a ellas): 0 = person, 29 = frisbee. La 32 (sports ball) se descartó:
# en nuestros partidos marca sobre todo conos y balones del fondo.
PERSON_CLASS = 0
DISC_CLASSES = (29,)


@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) en píxeles del frame original
    confidence: np.ndarray  # (N,)
    class_id: np.ndarray    # (N,)


class YoloDetector:
    def __init__(self, weights: str | None = None, conf: float = 0.25):
        from ultralytics import YOLO  # import diferido: pesa ~1 s

        self.model = YOLO(str(settings.weights_path(weights or settings.detector_weights)))
        self.conf = conf
        # Los pesos propios (persona=0, disco=1) pasan el disco al 29 de COCO para que el resto del código no cambie.
        self.ids = np.array([29 if n == "disco" else i for i, n in sorted(self.model.names.items())])

    def detect_batch(self, frames: list[np.ndarray]) -> list[Detections]:
        results = self.model.predict(
            frames,
            imgsz=settings.infer_width,
            half=settings.device != "cpu",  # FP16 obligatorio para caber en 6 GB; la CPU no lo soporta
            device=settings.device,
            conf=self.conf,
            verbose=False,
        )
        out = []
        for r in results:
            b = r.boxes
            out.append(
                Detections(
                    xyxy=b.xyxy.cpu().numpy(),
                    confidence=b.conf.cpu().numpy(),
                    class_id=self.ids[b.cls.cpu().numpy().astype(int)],
                )
            )
        return out
