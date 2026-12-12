"""Marca el disco en los frames del dataset, uno tras otro. Se guarda en cada paso: puedes cerrar y seguir luego.

Uso: uv run python services/cv-worker/scripts/marcar_disco.py [--meta 500]

  mover el ratón      la lupa (arriba, lado contrario) amplía 6x lo que hay bajo el cursor
  clic                marca el disco y pasa al siguiente
  rueda / + y -       tamaño de la marca (ajústala al ancho del disco en la lupa)
  espacio             el disco no se ve (fuera de cuadro o tapado)
  s                   saltar: dudoso, o el frame no es de juego (no se usará para entrenar)
  a                   volver al anterior
  q o Esc             salir

Las marcas quedan en data/dataset/disco.json: {"NNN_partido": [cx, cy, w, h] | null | "saltar"} (en píxeles).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ultimate_cv.config import REPO_ROOT
from ultimate_cv.ui import LENS, VOLT, lens

DATASET = REPO_ROOT / "data" / "dataset"
MARKS = DATASET / "disco.json"
WIN = "Ultrack - marcar disco"
VIEW_W = 1600
RATIO = 0.6  # alto/ancho de la caja: el disco casi siempre se ve inclinado


def save(marks: dict) -> None:
    tmp = MARKS.with_suffix(".tmp")
    tmp.write_text(json.dumps(marks, indent=0))
    tmp.replace(MARKS)  # nunca deja el archivo a medias


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=int, default=500)
    meta = ap.parse_args().meta

    images: list[Path] = sorted(DATASET.glob("images/*/*.jpg"), key=lambda p: p.name)
    if not images:
        raise SystemExit("No hay frames: ejecuta antes preparar_dataset.py")
    marks: dict = json.loads(MARKS.read_text()) if MARKS.exists() else {}
    i = next((k for k, p in enumerate(images) if p.stem not in marks), 0)
    mouse = {"x": 0, "y": 0, "click": None, "size": 16}

    def on_mouse(event, x, y, flags, _):
        mouse["x"], mouse["y"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["click"] = (x, y)  # donde se hizo clic, no donde esté el cursor al procesarlo
        elif event == cv2.EVENT_MOUSEWHEEL:
            mouse["size"] = int(np.clip(mouse["size"] + (2 if flags > 0 else -2), 6, 60))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    while 0 <= i < len(images):
        name = images[i].stem
        frame = cv2.imread(str(images[i]))
        scale = VIEW_W / frame.shape[1]
        view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        state = ""
        if name in marks:
            mark = marks[name]
            state = " | sin disco" if mark is None else " | saltado" if mark == "saltar" else " | marcado"
            if isinstance(mark, list):
                cv2.circle(view, (int(mark[0] * scale), int(mark[1] * scale)), 14, VOLT, 2)
        mouse["click"] = None
        while True:
            x, y = mouse["x"] / scale, mouse["y"] / scale
            canvas = view.copy()
            left = mouse["x"] > VIEW_W / 2
            canvas[40:40 + LENS, (10 if left else VIEW_W - LENS - 10):][:, :LENS] = lens(
                frame, x, y, (mouse["size"], mouse["size"] * RATIO))
            cv2.rectangle(canvas, (0, 0), (VIEW_W, 36), (25, 15, 11), -1)
            cv2.putText(canvas, f"{len(marks)}/{meta}{state} | clic=disco  espacio=no se ve  s=saltar  a=anterior  q=salir",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(WIN, canvas)
            key = cv2.waitKey(15) & 0xFF
            if mouse["click"]:
                marks[name] = [*(round(v / scale, 1) for v in mouse["click"]), mouse["size"], round(mouse["size"] * RATIO, 1)]
            elif key == ord(" "):
                marks[name] = None
            elif key == ord("s"):
                marks[name] = "saltar"
            elif key == ord("a"):
                i = max(i - 1, 0)
                break
            elif key in (ord("+"), ord("-")):
                mouse["size"] = int(np.clip(mouse["size"] + (2 if key == ord("+") else -2), 6, 60))
                continue
            elif key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                print(f"{len(marks)} frames revisados, guardado en {MARKS}")
                return
            else:
                continue
            save(marks)
            if len(marks) == meta:
                print(f"Meta alcanzada: {meta} frames. Puedes seguir o salir con q.")
            i += 1
            break
    print(f"{len(marks)} frames revisados, no quedan más")


if __name__ == "__main__":
    main()
