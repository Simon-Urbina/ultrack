"""Sigue el movimiento de la cámara en todo el video. Es el paso previo a calibrar_movil.py.

Uso: uv run python services/cv-worker/scripts/seguir_camara.py video.mp4

Guarda <video>.camara.npz: map_ids (N,) con el mapa de cada frame (-1 = sin ubicar), to_map (N, 3, 3) y
cuts (N,), True donde empieza otra toma.
"""
import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from ultimate_cv.calibration.camera import CameraTracker, overlay_mask
from ultimate_cv.calibration.refine import key_corrections

OVERLAY_SAMPLES = 30

ap = argparse.ArgumentParser()
ap.add_argument("video")
video = Path(ap.parse_args().video)

cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise SystemExit(f"No se pudo abrir {video}")
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
samples = []
for k in np.linspace(0.1 * total, 0.95 * total, OVERLAY_SAMPLES).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
    ok, frame = cap.read()
    if ok:
        samples.append(frame)
tracker = CameraTracker(overlay_mask(samples))
del samples
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

partial = video.with_suffix(".camara.parcial.pkl")  # el seguimiento tarda horas: si falla la corrección, no se repite
if partial.exists():
    map_ids, to_map, key_ids, cuts, tracker.keys = pickle.loads(partial.read_bytes())
    print(f"Seguimiento recuperado de {partial.name}", flush=True)
else:
    map_ids, to_map, key_ids, cuts, t0 = [], [], [], [], time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h = tracker.update(frame)
        if tracker.discard:
            map_ids[-tracker.discard:] = [-1] * tracker.discard
            to_map[-tracker.discard:] = [np.full((3, 3), np.nan)] * tracker.discard
        map_ids.append(-1 if h is None else tracker.map_id)
        to_map.append(np.full((3, 3), np.nan) if h is None else h)
        key_ids.append(tracker.key_idx)
        cuts.append(tracker.cut)
        if len(map_ids) % 5000 == 0:
            print(f"{len(map_ids)}/{total} frames, {len(map_ids) / (time.perf_counter() - t0):.0f} por segundo", flush=True)
    tmp = partial.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps((map_ids, to_map, key_ids, cuts, tracker.keys)))
    tmp.replace(partial)
if not map_ids:
    raise SystemExit("No se leyó ningún frame")

ids = np.array(map_ids, dtype=np.int32)
fixes = key_corrections(tracker, (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
to_map = [h if i < 0 else fixes[k] @ h for i, k, h in zip(ids, key_ids, to_map)]
cap.release()
out = video.with_suffix(".camara.npz")
np.savez_compressed(out, map_ids=ids, to_map=np.array(to_map), cuts=np.array(cuts))
partial.unlink()
found, counts = np.unique(ids[ids >= 0], return_counts=True)
print(f"Ubicados {np.mean(ids >= 0):.1%} de {len(ids)} frames en {len(found)} mapas; "
      f"el mayor cubre {counts.max(initial=0) / len(ids):.1%}. Guardado en {out.name}")
