"""Lleva todos los partidos por los mismos pasos, uno tras otro: seguir la cámara, unir sus mapas y, si la cancha ya está
calibrada, procesarlo.

Uso: uv run python services/cv-worker/scripts/procesar_partidos.py [--solo nombre] [--camara] [--estado]

Reanudable: se salta lo que ya está hecho, y si un partido falla sigue con el siguiente. La calibración es a mano
(calibrar_movil.py). Los equipos, lados y horas de cada partido están en services/cv-worker/partidos.json. El avance
de cada paso queda en data/procesamiento/<partido>.<paso>.log.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ultimate_cv.db import connection as db

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
MATCHES = json.loads((HERE.parent / "partidos.json").read_text(encoding="utf8"))
LOGS = ROOT / "data" / "procesamiento"
CAMERAS = 2  # seguimientos a la vez: usan CPU; con más, el PC queda lento para otra cosa


def videos(only: str) -> list[Path]:
    return sorted(v for split in ("entrenamiento", "prueba") for v in (ROOT / "data" / "videos" / split).glob("*/*.mp4")
                  if only in v.stem)


def processed() -> set[str]:
    with db.connect() as conn:
        return {Path(p).name for p, in conn.execute("SELECT video_path FROM matches WHERE status = 'done'")}


def pending_step(video: Path, done: set[str]) -> str:
    if video.name in done:
        return "listo"
    if not video.with_suffix(".camara.npz").exists():
        return "camara"
    if not video.with_suffix(".camara_separada.npz").exists():
        return "unir"
    if not video.with_suffix(".campo.json").exists():
        return "calibrar"
    return "proceso" if "claro-ataca" in MATCHES.get(video.stem, {}) else "datos"  # sin ese lado no se sabe qué es gol


def run(video: Path, step: str, script: str, *args: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    t = time.time()
    print(f"{time.strftime('%d/%m %H:%M')}  {video.stem}: empieza {step}", flush=True)
    with open(LOGS / f"{video.stem}.{step}.log", "w", encoding="utf8") as log:
        code = subprocess.run([sys.executable, "-u", str(HERE / script), str(video), *args], stdout=log, stderr=log,
                              stdin=subprocess.DEVNULL).returncode
    print(f"{time.strftime('%d/%m %H:%M')}  {video.stem}: {step} {'terminado' if code == 0 else f'FALLÓ ({code})'} "
          f"en {(time.time() - t) / 60:.0f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="", help="parte del nombre del video")
    ap.add_argument("--camara", action="store_true", help="solo la cámara, sin procesar")
    ap.add_argument("--estado", action="store_true", help="muestra qué le falta a cada partido y termina")
    ap.add_argument("--rehacer", action="store_true", help="vuelve a procesar los que ya están en la base, sin rehacer su cámara")
    args = ap.parse_args()

    todo, done = videos(args.solo), processed()
    if args.estado:
        for v in todo:
            print(f"{pending_step(v, done):9} {v.stem}")
        return
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # que el PC no se suspenda mientras trabaja
    with ThreadPoolExecutor(CAMERAS) as pool:
        for v in todo:
            if pending_step(v, done) == "camara":
                pool.submit(run, v, "camara", "seguir_camara.py")
    for v in todo:  # desde aquí, uno por uno: comparten la GPU
        if args.rehacer:  # solo el proceso: cámara y cancha ya están (USA–Colombia es anterior a unir_mapas y no la tiene)
            run(v, "proceso", "process_video.py", *(f"--{k}={x}" for k, x in MATCHES[v.stem].items()))
            continue
        if pending_step(v, done) == "unir":
            run(v, "unir", "unir_mapas.py")
        if not args.camara and pending_step(v, done) == "proceso":
            run(v, "proceso", "process_video.py", *(f"--{k}={x}" for k, x in MATCHES[v.stem].items()))


if __name__ == "__main__":
    main()
