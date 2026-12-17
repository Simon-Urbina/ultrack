"""Entrena el detector propio (clase 0 persona, clase 1 disco) con las marcas de marcar_disco.py.

Uso: uv run python services/cv-worker/scripts/entrenar_detector.py [--epocas 60] [--imgsz 1280] [--lote 4]

Arma data/entreno/ con enlaces a las imágenes de data/dataset/ (no copia nada) y etiquetas que suman el disco a las
personas preetiquetadas. Los frames marcados "saltar" o sin marcar quedan fuera. Deja los pesos en
data/entreno/runs/<nombre>/weights/best.pt.
"""
import argparse
import json
import os
import shutil

from ultralytics import YOLO

from ultimate_cv.config import REPO_ROOT

DATASET = REPO_ROOT / "data" / "dataset"
OUT = REPO_ROOT / "data" / "entreno"
W, H = 1920, 1080  # preparar_dataset.py guarda todos los frames a 1080p


def disc_line(box: list[float]) -> str:
    cx, cy, w, h = box
    return f"1 {cx / W:.6f} {cy / H:.6f} {w / W:.6f} {h / H:.6f}"


assert disc_line([960, 540, 192, 108]) == "1 0.500000 0.500000 0.100000 0.100000"


def build() -> dict[str, int]:
    marks = json.loads((DATASET / "disco.json").read_text())
    shutil.rmtree(OUT / "images", ignore_errors=True)
    shutil.rmtree(OUT / "labels", ignore_errors=True)
    count = {"train": 0, "val": 0, "con disco": 0}
    for img in DATASET.glob("images/*/*.jpg"):
        mark = marks.get(img.stem, "saltar")
        if mark == "saltar":
            continue
        split = img.parent.name
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        os.link(img, OUT / "images" / split / img.name)
        people = (DATASET / "labels" / split / f"{img.stem}.txt").read_text().strip()
        lines = [people] if people else []
        if mark is not None:
            lines.append(disc_line(mark))
            count["con disco"] += 1
        (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines) + "\n")
        count[split] += 1
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: persona\n  1: disco\n")
    return count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--nombre", default="v1")
    ap.add_argument("--seguir", action="store_true", help="retoma un entrenamiento cortado desde su last.pt")
    args = ap.parse_args()
    last = OUT / "runs" / args.nombre / "weights" / "last.pt"
    if args.seguir:
        YOLO(str(last)).train(resume=True)
    else:
        print("Frames:", build())
        YOLO(str(REPO_ROOT / "weights" / "yolo26s.pt")).train(data=str(OUT / "data.yaml"), epochs=args.epocas, imgsz=args.imgsz, batch=args.lote,
                                                             project=str(OUT / "runs"), name=args.nombre, exist_ok=True,
                                                             workers=2, patience=20, close_mosaic=10)
    metrics = YOLO(str(OUT / "runs" / args.nombre / "weights" / "best.pt")).val(data=str(OUT / "data.yaml"),
                                                                             imgsz=args.imgsz, batch=args.lote)
    for i, name in metrics.names.items():
        p, r, ap50, ap = metrics.box.class_result(i)
        print(f"{name}: precisión {p:.2f}, recall {r:.2f}, mAP50 {ap50:.2f}, mAP50-95 {ap:.2f}")


if __name__ == "__main__":
    main()
