"""Extrae frames de los partidos de entrenamiento y preetiqueta a las personas (formato YOLO).

Uso: uv run python services/cv-worker/scripts/preparar_dataset.py [--por-partido 160]
Si la laptop está caliente y la GPU baja a 210 MHz, con DEVICE=cpu resulta ~10 veces más rápido.

Deja en data/dataset/:
  images/{train,val}/<NNN>_<partido>.jpg   el número va primero: en orden alfabético se alternan los partidos
  labels/{train,val}/<NNN>_<partido>.txt   "0 cx cy w h" por persona (el disco se marca con marcar_disco.py)
Es reanudable (con el mismo --por-partido): salta los frames que ya tienen etiqueta. Los partidos de prueba nunca se tocan.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ultimate_cv.config import REPO_ROOT, settings

VIDEOS = REPO_ROOT / "data" / "videos" / "entrenamiento"
DATASET = REPO_ROOT / "data" / "dataset"
# Validación con partidos completos: frames del mismo partido en train y val inflarían la métrica.
VAL = {"open_oregon_colorado", "femenino_scandal_grut", "mixto_mixtape_red-flag"}
PERSON_CONF = 0.35
IMGSZ = 1920  # al fondo de la cancha una persona mide ~40 px


def sample_times(name: str, duration: float, n: int) -> list[float]:
    """Un instante al azar dentro de cada uno de los n tramos iguales; siempre los mismos para un partido."""
    rng, step = random.Random(name), duration / n
    times = [(i + rng.random()) * step for i in range(n)]
    rng.shuffle(times)  # así los primeros NNN ya cubren todo el partido
    return times


assert sorted(int(t // 10) for t in sample_times("x", 50, 5)) == [0, 1, 2, 3, 4]  # un instante por tramo


def duration(video: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def grab(video: Path, t: float) -> np.ndarray | None:
    """Un frame en t. ffmpeg salta en ~0,5 s; cv2.VideoCapture.set tardaba varios segundos con estos videos."""
    img = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "bmp", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL).stdout
    return cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR) if img else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-partido", type=int, default=160)
    n = ap.parse_args().por_partido

    from ultralytics import YOLO
    model = YOLO(str(settings.weights_path(settings.detector_weights)))

    for video in sorted(VIDEOS.glob("*/*.mp4")):
        split = "val" if video.stem in VAL else "train"
        images, labels = DATASET / "images" / split, DATASET / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        done = failed = 0
        for i, t in enumerate(sample_times(video.stem, duration(video), n)):
            stem = f"{i:03d}_{video.stem}"
            if (labels / f"{stem}.txt").exists():
                continue
            frame = grab(video, t)
            if frame is None:
                failed += 1
                continue
            boxes = model.predict(frame, imgsz=IMGSZ, half=settings.device != "cpu", device=settings.device, classes=[0],
                                  conf=PERSON_CONF, verbose=False)[0].boxes.xywhn.cpu().numpy()
            cv2.imwrite(str(images / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            # La etiqueta va al final: si se interrumpe, el frame se repite en la siguiente pasada.
            (labels / f"{stem}.txt").write_text("".join(f"0 {' '.join(f'{v:.6f}' for v in b)}\n" for b in boxes))
            done += 1
        print(f"{split}/{video.stem}: {done} nuevos" + (f", {failed} fallidos" if failed else ""), flush=True)


if __name__ == "__main__":
    main()
