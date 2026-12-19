"""Suma al dataset los frames donde el detector propio duda del disco, para marcarlos con marcar_disco.py y reentrenar.

Uso: uv run python services/cv-worker/scripts/elegir_dificiles.py [--por-partido 32] [--candidatos 150]

De cada partido de entrenamiento mira --candidatos instantes al azar (otros que los de preparar_dataset.py) y se queda
con los --por-partido en que el disco más probable tiene confianza entre DUDA_MIN y DUDA_MAX: disco en la mano, en el aire,
borroso o algo que se le parece. Si no alcanzan, completa con frames donde no vio ningún disco.
Quedan en data/dataset/ como d<NNN>_<partido>, con las personas ya etiquetadas. Es reanudable.
"""
import argparse

import cv2

from preparar_dataset import DATASET, VAL, VIDEOS, duration, grab, sample_times
from ultimate_cv.config import settings

DUDA_MIN, DUDA_MAX = 0.05, 0.5
PERSON_CONF = 0.35


def pick(scores: list[float], n: int) -> list[int]:
    """Índices de los n más dudosos (cerca de 0.25); luego, los que no vieron disco."""
    doubtful = sorted((i for i, s in enumerate(scores) if DUDA_MIN <= s < DUDA_MAX), key=lambda i: abs(scores[i] - 0.25))
    return (doubtful + [i for i, s in enumerate(scores) if s < DUDA_MIN])[:n]


assert pick([0.9, 0.24, 0.0, 0.45, 0.06], 3) == [1, 4, 3]
assert pick([0.9, 0.0, 0.3], 3) == [2, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-partido", type=int, default=32)
    ap.add_argument("--candidatos", type=int, default=150)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(settings.weights_path(settings.detector_weights)))
    assert model.names.get(1) == "disco", "hace falta el detector propio (DETECTOR_WEIGHTS=weights/ultrack_v1.pt)"

    for video in sorted(VIDEOS.glob("*/*.mp4")):
        split = "val" if video.stem in VAL else "train"
        images, labels = DATASET / "images" / split, DATASET / "labels" / split
        if len(list(labels.glob(f"d*_{video.stem}.txt"))) >= args.por_partido:
            continue
        times = sample_times(video.stem + "-dificiles", duration(video), args.candidatos)
        scores, people = [], {}  # sin guardar los frames: 150 a 1080p no caben con la RAM libre de este PC
        for t in times:
            frame = grab(video, t)
            if frame is None:
                scores.append(1.0)  # nunca se elige
                continue
            b = model.predict(frame, imgsz=settings.infer_width, half=settings.device != "cpu", device=settings.device,
                              conf=DUDA_MIN, verbose=False)[0].boxes
            cls, conf = b.cls.cpu().numpy(), b.conf.cpu().numpy()
            scores.append(float(conf[cls == 1].max()) if (cls == 1).any() else 0.0)
            people[len(scores) - 1] = b.xywhn.cpu().numpy()[(cls == 0) & (conf >= PERSON_CONF)]
        for k, i in enumerate(pick(scores, args.por_partido)):
            if (frame := grab(video, times[i])) is None:
                continue
            stem = f"d{k:03d}_{video.stem}"
            cv2.imwrite(str(images / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (labels / f"{stem}.txt").write_text("".join(f"0 {' '.join(f'{v:.6f}' for v in p)}\n" for p in people[i]))
        print(f"{split}/{video.stem}: {sum(DUDA_MIN <= s < DUDA_MAX for s in scores)} dudosos de {len(scores)}", flush=True)


if __name__ == "__main__":
    main()
