"""Une en uno solo los mapas que dejó seguir_camara.py y recoloca cada tramo del video en él.

Uso: uv run python services/cv-worker/scripts/unir_mapas.py video.mp4

Hace falta cuando seguir_camara.py reparte el partido en varios mapas: así la cancha se calibra una sola vez.
Compara vistas de todo el video entre sí, ajusta a la vez el giro y el zoom de las que son de la cámara principal
y ubica con ellas un frame cada STEP. Los frames de en medio conservan el movimiento ya seguido. Lo que es de otra
cámara queda sin ubicar. Reescribe <video>.camara.npz y deja el anterior en <video>.camara_separada.npz.
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ultimate_cv.calibration.camera import WORK_W, overlay_mask
from ultimate_cv.calibration.join import fill, fit_views, locate, match, spread

STEP = 90          # frames entre anclas
VIEWS = 160        # vistas con las que se arma el mapa
BEST = 5           # vistas contra las que se ubica cada ancla

ap = argparse.ArgumentParser()
ap.add_argument("video")
video = Path(ap.parse_args().video)
camera, original = video.with_suffix(".camara.npz"), video.with_suffix(".camara_separada.npz")
data = np.load(original if original.exists() else camera)
map_ids, to_map, cuts = data["map_ids"], data["to_map"], data["cuts"]
n = len(map_ids)

# Tramos seguidos sin interrupción: dentro de ellos vale el movimiento ya medido.
breaks = np.flatnonzero(np.r_[True, (map_ids[1:] != map_ids[:-1]) | cuts[1:], True])
runs = [(a, b) for a, b in zip(breaks, breaks[1:]) if map_ids[a] >= 0]
wanted = sorted({k for a, b in runs for k in (*range(a, b, STEP), b - 1)})

cap = cv2.VideoCapture(str(video))
size = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
samples = []
for k in np.linspace(0.1 * n, 0.95 * n, 30).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
    ok, frame = cap.read()
    if ok:
        samples.append(frame)
mask = 255 - overlay_mask(samples)
del samples
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

device = "cuda" if torch.cuda.is_available() else "cpu"
s = WORK_W / size[0]
center = size * s / 2
# Umbral bajo: en las tomas cerradas casi todo es pasto, y su textura es lo único que se repite de un momento a otro.
sift, feats, t0, idx = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.015), {}, time.perf_counter(), 0
for k in wanted:
    while idx < k and cap.grab():
        idx += 1
    ok, frame = cap.read()
    idx += 1
    if not ok:
        break
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    points, desc = sift.detectAndCompute(gray, mask)
    if desc is not None and len(points) >= 50:
        desc = torch.tensor(desc, device=device)
        desc = (desc / desc.sum(dim=1, keepdim=True)).sqrt()  # RootSIFT: ya queda con norma 1
        if device == "cuda":
            desc = desc.half()  # la mitad de memoria: otro partido puede estar usando la GPU
        feats[k] = np.float32([p.pt for p in points]) - center.astype(np.float32), desc
cap.release()
print(f"{len(feats)} anclas leídas en {time.perf_counter() - t0:.0f} s", flush=True)

keys = list(feats)
views = [feats[keys[i]] for i in np.unique(np.linspace(0, len(keys) - 1, VIEWS).astype(int))]
try:
    world = fit_views(views)  # vista -> matriz píxel -> dirección; solo las de la cámara principal
except ValueError as e:  # una cámara que se desplaza no cabe en un solo mapa
    world = {}
    print(e, flush=True)
print(f"Mapa con {len(world)} de {len(views)} vistas, {time.perf_counter() - t0:.0f} s", flush=True)

near = {i: views[i] for i in (spread(world) if world else [])}
anchors = {}
for i, (k, feat) in enumerate(feats.items()):
    found = sorted(((len(m[0]), j, m) for j, v in near.items() if (m := match(feat, v)) is not None), key=lambda x: -x[0])[:BEST]
    if (ray := locate([(p, q, h, world[j]) for _, j, (p, q, h) in found])) is not None:
        anchors[k] = ray
    if i % 500 == 499:
        print(f"{i + 1}/{len(feats)} anclas, {len(anchors)} ubicadas, {time.perf_counter() - t0:.0f} s", flush=True)

to_work = np.array([[s, 0, -center[0]], [0, s, -center[1]], [0, 0, 1.0]])
rays, gaps = fill(runs, {k: ray @ to_work for k, ray in anchors.items()}, to_map, size)
ids = np.where(np.isnan(rays[:, 0, 0]), -1, 0).astype(np.int32)
before = np.bincount(map_ids[map_ids >= 0]).max() / n
if not original.exists():
    shutil.copy(camera, original)
if np.mean(ids >= 0) < before:
    print(f"Unidos solo se ubica {np.mean(ids >= 0):.1%}, y el mapa más grande ya cubría {before:.1%}: se deja como estaba")
    raise SystemExit
np.savez_compressed(camera, map_ids=ids, to_map=rays, cuts=cuts, anchors=np.array(list(anchors)))
print(f"Ubicados {np.mean(ids >= 0):.1%} de {n} frames en un solo mapa. Desacuerdo entre anclas vecinas: "
      f"mediana {np.median(gaps):.1f} px, p95 {np.percentile(gaps, 95):.1f} px. {time.perf_counter() - t0:.0f} s")
