"""Procesa un video calibrado y guarda tracking + eventos en PostgreSQL.

Uso: uv run python scripts/process_video.py ruta/al/video.mp4 --title "Final 2026"
"""
import argparse
from pathlib import Path

from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.pipeline import process_video

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--title", required=True)
args = ap.parse_args()

try:
    projector = FieldProjector.load(args.video)
except FileNotFoundError as e:
    raise SystemExit(str(e))
match_id = process_video(str(Path(args.video).resolve()), args.title, projector)
print("Partido procesado, id =", match_id)
