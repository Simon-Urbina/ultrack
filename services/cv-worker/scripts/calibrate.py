"""Marca las 4 esquinas de la cancha en el primer frame y guarda la homografía.

Uso: uv run python scripts/calibrate.py ruta/al/video.mp4 [--frame 0]
"""
import argparse
from pathlib import Path

import cv2

from ultimate_cv.calibration.homography import compute_homography, pick_corners_interactive, to_json

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--frame", type=int, default=0)
args = ap.parse_args()

cap = cv2.VideoCapture(args.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("No se pudo leer el frame")

h = compute_homography(pick_corners_interactive(frame))
out = Path(args.video).with_suffix(".homography.json")
out.write_text(to_json(h))
print("Homografía guardada en", out)
