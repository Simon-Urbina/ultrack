"""Procesa un video calibrado y guarda tracking + eventos en PostgreSQL.

Uso: uv run python scripts/process_video.py ruta/al/video.mp4 --title "Final 2026"
"""
import argparse
from pathlib import Path

from ultimate_cv.calibration.homography import from_json
from ultimate_cv.pipeline import process_video

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--title", required=True)
args = ap.parse_args()

hfile = Path(args.video).with_suffix(".homography.json")
if not hfile.exists():
    raise SystemExit(f"Falta {hfile.name}: ejecuta primero scripts/calibrate.py")
match_id = process_video(args.video, args.title, from_json(hfile.read_text()))
print("Partido procesado, id =", match_id)
