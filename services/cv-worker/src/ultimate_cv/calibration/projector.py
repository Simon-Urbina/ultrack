"""Homografía píxeles -> metros de cada frame, con cámara fija o móvil.

Archivos junto al video:
  <video>.homography.json   cámara fija: una sola matriz (calibrate.py)
  <video>.camara.npz        cámara móvil: mapa y matriz de cada frame (seguir_camara.py)
  <video>.campo.json        cámara móvil: marcas y matriz de cada mapa a metros (calibrar_movil.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ultimate_cv.calibration.homography import from_json


class FieldProjector:
    def __init__(self, fixed: np.ndarray | None = None, map_ids: np.ndarray | None = None,
                 to_map: np.ndarray | None = None, fields: dict[int, np.ndarray] | None = None):
        self.fixed, self.map_ids, self.to_map, self.fields = fixed, map_ids, to_map, fields or {}

    @classmethod
    def load(cls, video: str | Path) -> FieldProjector:
        video = Path(video)
        fixed, camera, field = (video.with_suffix(s) for s in (".homography.json", ".camara.npz", ".campo.json"))
        if camera.exists() and field.exists():
            data = np.load(camera)
            fields = {int(k): np.array(v["h"]) for k, v in json.loads(field.read_text())["mapas"].items() if v["h"]}
            return cls(map_ids=data["map_ids"], to_map=data["to_map"], fields=fields)
        if fixed.exists():
            return cls(fixed=from_json(fixed.read_text()))
        raise FileNotFoundError(f"Falta calibrar {video.name}: usa calibrate.py (cámara fija) "
                                "o seguir_camara.py y calibrar_movil.py (cámara móvil)")

    def at(self, frame_idx: int) -> np.ndarray | None:
        """None si el frame no se pudo ubicar o su toma no está calibrada."""
        if self.fixed is not None:
            return self.fixed
        if frame_idx >= len(self.map_ids) or (field := self.fields.get(int(self.map_ids[frame_idx]))) is None:
            return None
        h = field @ self.to_map[frame_idx]
        return h / h[2, 2]
