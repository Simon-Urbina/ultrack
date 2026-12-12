"""Prueba de la Fase 1: calibración por homografía + detección YOLO (FP16) sobre un tramo de video.

Uso: uv run python services/cv-worker/scripts/smoke_test.py data/videos/prueba/mixto/partido.mp4 [--frames 300] [--start 0]

- Si no existe <video>.homography.json, abre la ventana para marcar las 4 esquinas y la guarda.
- Lee el video por streaming en lotes (nunca entero en RAM).
- Guarda en data/outputs/<video>/: video anotado (bbox + metros) y minimapa 2D con los pies proyectados.
- Reporta FPS de inferencia y pico de VRAM.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ultimate_cv.calibration.homography import (
    compute_homography, from_json, pick_corners_interactive, project_points, to_json,
)
from ultimate_cv.config import FIELD_LENGTH_M, FIELD_WIDTH_M, ENDZONE_DEPTH_M, REPO_ROOT, settings
from ultimate_cv.detectors.yolo import PERSON_CLASS, YoloDetector
from ultimate_cv.tracking.tracker import foot_points

MARGIN_M = 3.0      # tolerancia fuera de la cancha (jugadores en la banda)
PX_PER_M = 10       # escala del minimapa


def read_frames(cap: cv2.VideoCapture, n: int, batch: int):
    buf: list[np.ndarray] = []
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        buf.append(frame)
        if len(buf) == batch:
            yield buf
            buf = []
    if buf:
        yield buf


def in_field(pts_m: np.ndarray) -> np.ndarray:
    x, y = pts_m[:, 0], pts_m[:, 1]
    return (x > -MARGIN_M) & (x < FIELD_LENGTH_M + MARGIN_M) & (y > -MARGIN_M) & (y < FIELD_WIDTH_M + MARGIN_M)


def field_canvas() -> np.ndarray:
    pad = 30
    w, h = int(FIELD_LENGTH_M * PX_PER_M) + 2 * pad, int(FIELD_WIDTH_M * PX_PER_M) + 2 * pad
    img = np.full((h, w, 3), (25, 15, 11), np.uint8)  # #0B0F19 en BGR
    line = (55, 41, 31)                                 # #1F2937
    cv2.rectangle(img, (pad, pad), (w - pad, h - pad), (120, 120, 120), 1)
    for xm in (ENDZONE_DEPTH_M, FIELD_LENGTH_M - ENDZONE_DEPTH_M):
        x = pad + int(xm * PX_PER_M)
        cv2.line(img, (x, pad), (x, h - pad), (120, 120, 120), 1)
    for xm in range(10, int(FIELD_LENGTH_M), 10):
        x = pad + xm * PX_PER_M
        cv2.line(img, (x, pad), (x, h - pad), line, 1)
    return img


def to_canvas(pts_m: np.ndarray) -> np.ndarray:
    return (pts_m * PX_PER_M + 30).astype(int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--start", type=int, default=0, help="frame inicial")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    hfile = video.with_suffix(".homography.json")
    if hfile.exists():
        H = from_json(hfile.read_text())
        print("Usando homografía existente:", hfile)
    else:
        ok, first = cap.read()
        if not ok:
            raise SystemExit("No se pudo leer el primer frame")
        H = compute_homography(pick_corners_interactive(first))
        hfile.write_text(to_json(H))
        print("Homografía guardada en", hfile)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    out_dir = REPO_ROOT / "data" / "outputs" / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 1280 / w)  # el video anotado se guarda a 720p para no pesar gigas
    ow, oh = int(w * scale), int(h * scale)
    writer = cv2.VideoWriter(str(out_dir / "anotado.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))

    detector = YoloDetector()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    else:
        print("AVISO: CUDA no disponible, esto correrá en CPU y será lento")

    minimap = field_canvas()
    n_frames, players_per_frame, t0 = 0, [], time.perf_counter()
    for batch in read_frames(cap, args.frames, settings.batch_size):
        for frame, det in zip(batch, detector.detect_batch(batch)):
            people = det.xyxy[det.class_id == PERSON_CLASS]
            pts_m = project_points(H, foot_points(people))
            keep = in_field(pts_m) if len(pts_m) else np.zeros(0, bool)
            players_per_frame.append(int(keep.sum()))

            for (x1, y1, x2, y2), (xm, ym), k in zip(people, pts_m, keep):
                color = (94, 197, 34) if k else (90, 90, 90)  # verde en cancha, gris fuera
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                if k:
                    cv2.putText(frame, f"{xm:.1f},{ym:.1f}m", (int(x1), int(y1) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            for cx, cy in to_canvas(pts_m[keep]):
                cv2.circle(minimap, (int(cx), int(cy)), 2, (246, 130, 59), -1)
            writer.write(cv2.resize(frame, (ow, oh)) if scale < 1 else frame)
            n_frames += 1
    elapsed = time.perf_counter() - t0
    cap.release()
    writer.release()
    cv2.imwrite(str(out_dir / "minimapa.png"), minimap)

    if n_frames == 0:
        raise SystemExit("No se leyó ningún frame")
    print(f"\nFrames procesados: {n_frames} en {elapsed:.1f} s ({n_frames / elapsed:.1f} FPS de inferencia)")
    print(f"Jugadores en cancha por frame: media {np.mean(players_per_frame):.1f}, "
          f"min {min(players_per_frame)}, max {max(players_per_frame)} (lo esperado son 14)")
    if cuda:
        print(f"Pico de VRAM (PyTorch): {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (objetivo < 4,2 GB)")
    print("Resultados en", out_dir)


if __name__ == "__main__":
    main()
