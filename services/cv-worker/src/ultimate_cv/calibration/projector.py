"""Homografía píxeles -> metros de cada frame, con cámara fija o móvil.

Archivos junto al video:
  <video>.homography.json   cámara fija: una sola matriz (calibrate.py)
  <video>.camara.npz        cámara móvil: mapa, matriz y cortes de cada frame (seguir_camara.py)
  <video>.campo.json        cámara móvil: marcas sobre las líneas de la cancha (calibrar_movil.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ultimate_cv.calibration.homography import fit_landmarks, from_json
from ultimate_cv.config import FIELDS


def load_marks(path: Path, map_ids: np.ndarray) -> dict[int, list[dict]]:
    """Marcas de cada mapa. Se agrupan por el mapa actual de su frame: si se repite el seguimiento, siguen valiendo."""
    out: dict[int, list[dict]] = {}
    for entry in json.loads(path.read_text())["mapas"].values():
        for m in entry["marcas"]:
            if m["frame"] < len(map_ids) and map_ids[m["frame"]] >= 0:
                out.setdefault(int(map_ids[m["frame"]]), []).append(m)
    return out


def fit_field(marks: list[dict], to_map: np.ndarray) -> np.ndarray | None:
    """Matriz mapa -> metros, o None si faltan marcas."""
    if not marks:
        return None
    try:
        return fit_landmarks(np.array([to_map[m["frame"]] @ [*m["px"], 1.0] for m in marks]), [m["m"] for m in marks])
    except ValueError:
        return None


class FieldProjector:
    def __init__(self, fixed: np.ndarray | None = None, map_ids: np.ndarray | None = None,
                 to_map: np.ndarray | None = None, fields: dict[int, np.ndarray] | None = None,
                 cuts: np.ndarray | None = None, field_type: str = "wfdf"):
        self.field_type, self.size = field_type, FIELDS[field_type]
        self.fixed, self.map_ids, self.to_map, self.fields = fixed, map_ids, to_map, fields or {}
        self.cuts = cuts

    @classmethod
    def load(cls, video: str | Path) -> FieldProjector:
        video = Path(video)
        fixed, camera, field = (video.with_suffix(s) for s in (".homography.json", ".camara.npz", ".campo.json"))
        if camera.exists() and field.exists():
            data = np.load(camera)
            if "cuts" not in data:
                raise FileNotFoundError(f"{camera.name} es de una versión anterior: repite seguir_camara.py "
                                        "(las marcas de la cancha se conservan)")
            map_ids, to_map = data["map_ids"], data["to_map"]
            fits = {k: fit_field(v, to_map) for k, v in load_marks(field, map_ids).items()}
            return cls(map_ids=map_ids, to_map=to_map, fields={k: h for k, h in fits.items() if h is not None},
                       cuts=data["cuts"], field_type=json.loads(field.read_text()).get("cancha", "wfdf"))
        if fixed.exists():
            return cls(fixed=from_json(fixed.read_text()))
        raise FileNotFoundError(f"Falta calibrar {video.name}: usa calibrate.py (cámara fija) "
                                "o seguir_camara.py y calibrar_movil.py (cámara móvil)")

    def is_cut(self, frame_idx: int) -> bool:
        """True si en este frame empieza otra toma."""
        return self.cuts is not None and frame_idx < len(self.cuts) and bool(self.cuts[frame_idx])

    def at(self, frame_idx: int) -> np.ndarray | None:
        """None si el frame no se pudo ubicar o su toma no está calibrada."""
        if self.fixed is not None:
            return self.fixed
        if frame_idx >= len(self.map_ids) or (field := self.fields.get(int(self.map_ids[frame_idx]))) is None:
            return None
        h = field @ self.to_map[frame_idx]
        return h / h[2, 2]
