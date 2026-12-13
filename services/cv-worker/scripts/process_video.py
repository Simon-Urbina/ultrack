"""Procesa un video calibrado y guarda tracking + eventos en PostgreSQL.

Uso: uv run python scripts/process_video.py ruta/al/video.mp4 --title "Final 2026" --claro "Colombia" --oscuro "Estados Unidos"
"""
import argparse
from pathlib import Path

from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.pipeline import process_video

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--title", required=True)
ap.add_argument("--claro", help="nombre del equipo de camiseta más clara")
ap.add_argument("--oscuro", help="nombre del equipo de camiseta más oscura")
ap.add_argument("--claro-ataca", choices=["izquierda", "derecha"],
                help="hacia dónde ataca el equipo claro en el primer punto")
ap.add_argument("--claro-marcador", choices=["izquierda", "derecha", "arriba", "abajo"],
                help="lado del marcador de la transmisión donde está el equipo claro; suma los goles que no se vean")
ap.add_argument("--desde", type=float, default=0.0, help="segundo del video en que empieza el partido")
ap.add_argument("--hasta", type=float, help="segundo en que termina; útil si después hay resúmenes")
args = ap.parse_args()
SIDE = {"izquierda": "left", "derecha": "right", "arriba": "left", "abajo": "right", None: None}

try:
    projector = FieldProjector.load(args.video)
except FileNotFoundError as e:
    raise SystemExit(str(e))
match_id = process_video(str(Path(args.video).resolve()), args.title, projector, args.claro, args.oscuro,
                         SIDE[args.claro_ataca], SIDE[args.claro_marcador], args.desde, args.hasta)
print("Partido procesado, id =", match_id)
