"""Limpia las transmisiones de data/videos/crudos y las reparte en entrenamiento/prueba por división.

Uso:
  uv run python services/cv-worker/scripts/limpiar_videos.py                 # todos los .mp4 completos
  uv run python services/cv-worker/scripts/limpiar_videos.py --solo open_x   # uno solo
  uv run python services/cv-worker/scripts/limpiar_videos.py --analizar      # solo el JSON, sin cortar video

Por cada video deja en data/videos/<split>/<division>/:
  <nombre>.mp4              solo las tomas generales elevadas, sin audio (H.264 por NVENC)
  <nombre>.segmentos.json   rangos útiles en segundos del video original (para volver al crudo)
Es reanudable: salta los videos que ya tienen salida.
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ultimate_cv.config import REPO_ROOT, settings
from ultimate_cv.preprocess import SAMPLE_FPS, Sample, green_ratio, valid_segments

VIDEOS = REPO_ROOT / "data" / "videos"
# Un partido de prueba por división, de una transmisión distinta a las de entrenamiento.
PRUEBA = {"open_new-york-empire_dc-breeze", "femenino_united-states_france", "mixto_interligas-fecodv_final-2025"}
W, H = 640, 360
BATCH = 32


def sample_frames(video: Path):
    """Frames BGR a 640x360, SAMPLE_FPS por segundo (decodificar AV1 en CPU resultó más rápido que con NVDEC)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video),
           "-vf", f"fps={SAMPLE_FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size, i = W * H * 3, 0
    while (buf := p.stdout.read(size)) and len(buf) == size:
        yield i / SAMPLE_FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        i += 1
    if (rc := p.wait()) != 0:
        raise RuntimeError(f"ffmpeg falló leyendo {video.name} en t={i / SAMPLE_FPS:.0f}s (código {rc:#x})")


def analyze(video: Path, model) -> list[Sample]:
    samples: list[Sample] = []
    batch: list[tuple[float, np.ndarray]] = []

    def flush():
        res = model.predict([f for _, f in batch], imgsz=W, half=True, device=settings.device,
                            classes=[0], conf=0.3, verbose=False)
        for (t, f), r in zip(batch, res):
            hs = (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1]).cpu().numpy() / H
            samples.append(Sample(t, green_ratio(f), float(hs.max()) if len(hs) else 1.0, len(hs)))
        batch.clear()

    for t, f in sample_frames(video):
        batch.append((t, f))
        if len(batch) == BATCH:
            flush()
    if batch:
        flush()
    return samples


def _sum_tree(terms: list[str]) -> str:
    """a+b+c... como árbol balanceado: el parser de ffmpeg falla con cadenas de +100 términos."""
    if len(terms) == 1:
        return terms[0]
    m = len(terms) // 2
    return f"({_sum_tree(terms[:m])}+{_sum_tree(terms[m:])})"


assert _sum_tree(["a", "b", "c"]) == "(a+(b+c))"


def cut(src: Path, dst: Path, segs: list[tuple[float, float]]) -> None:
    expr = _sum_tree([f"between(t,{a:.2f},{b:.2f})" for a, b in segs])
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(f"select='{expr}',setpts=N/FRAME_RATE/TB")  # en archivo: la expresión puede ser muy larga
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-/filter:v", f.name,
                    "-an", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", str(tmp)], check=True)
    tmp.replace(dst)  # solo aparece el .mp4 final si el corte terminó bien
    Path(f.name).unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", help="nombre del video sin extensión")
    ap.add_argument("--analizar", action="store_true", help="solo calcular segmentos, sin cortar")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(settings.weights_path(settings.detector_weights)))

    # Excluye intermedios de yt-dlp (nombre.f399.mp4) mientras la descarga no termina de unir audio y video.
    raws = sorted(p for p in (VIDEOS / "crudos").glob("*.mp4")
                  if not re.search(r"\.(f\d+|tmp)$", p.stem) and (not args.solo or p.stem == args.solo))
    if not raws:
        raise SystemExit("No hay videos completos en data/videos/crudos")

    failed = []
    for src in raws:
        try:
            process(src, model, args.analizar)
        except Exception as e:  # un video dañado no debe frenar a los demás; se reintenta en la siguiente pasada
            failed.append(src.name)
            print(f"ERROR en {src.name}: {e}")
    if failed:
        print(f"fallaron: {', '.join(failed)}")


def process(src: Path, model, analizar: bool) -> None:
    division = src.stem.split("_")[0]
    split = "prueba" if src.stem in PRUEBA else "entrenamiento"
    out_dir = VIDEOS / split / division
    out_dir.mkdir(parents=True, exist_ok=True)
    dst, meta = out_dir / src.name, out_dir / f"{src.stem}.segmentos.json"
    if meta.exists() and (dst.exists() or not json.loads(meta.read_text())["segmentos"]):
        print(f"ya está: {split}/{division}/{src.name}")
        return

    t0 = time.perf_counter()
    if meta.exists():  # análisis ya hecho y el corte se interrumpió: solo falta cortar
        segs = [tuple(x) for x in json.loads(meta.read_text())["segmentos"]]
    else:
        samples = analyze(src, model)
        segs = valid_segments(samples)
        total = len(samples) / SAMPLE_FPS
        kept = sum(b - a for a, b in segs)
        meta.write_text(json.dumps({
            "video": src.name, "split": split, "division": division,
            "duracion_seg": round(total, 1), "util_seg": round(kept, 1), "segmentos": [[round(a, 2), round(b, 2)] for a, b in segs],
        }, indent=1))
        print(f"{src.stem}: {len(segs)} tramos, {kept / 60:.0f} de {total / 60:.0f} min útiles "
              f"({kept / max(total, 1):.0%}), análisis {time.perf_counter() - t0:.0f} s")
    if not analizar and segs:
        cut(src, dst, segs)
        print(f"  -> {split}/{division}/{src.name} ({time.perf_counter() - t0:.0f} s en total)")


if __name__ == "__main__":
    main()
