"""Ubica la cancha en un video con cámara móvil, marcando puntos sobre sus líneas en cualquier momento del video.

Uso: uv run python services/cv-worker/scripts/calibrar_movil.py video.mp4     (antes: seguir_camara.py)
En los partidos de la UFA añade --ufa, porque la cancha es más grande.

Elige la línea (o las dos líneas, si marcas un cruce) y haz clic sobre ella:
  1 2 3 4 5     fondo izquierdo, gol izquierdo, mitad, gol derecho, fondo derecho
  l / c         banda lejana / banda cercana
  b n           retroceder / avanzar 1 s          B N   10 s
  m             saltar al siguiente tramo sin calibrar
  p             vista promediada: quita jugadores y ruido y resalta las líneas que casi no se ven
  z             borrar la última marca
  q o Esc       salir (todo se guarda en cada marca)

Con marcas suficientes se dibuja la cancha encima: si coincide con las líneas reales, está bien. Conviene marcar
puntos repartidos, sobre todo cruces en ambos lados y en las dos bandas. Guarda <video>.campo.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ultimate_cv.calibration.projector import fit_field, load_marks
from ultimate_cv.config import FIELDS, Field
from ultimate_cv.ui import LENS, VOLT, lens

WIN = "Ultrack - calibrar camara movil"
VIEW_W = 1600


def field_lines(field: Field) -> tuple[dict, dict]:
    """Líneas que se pueden marcar, por su tecla: las que dan x y las que dan y."""
    return ({"1": ("fondo izq", 0.0), "2": ("gol izq", field.endzone), "3": ("mitad", field.length / 2),
             "4": ("gol der", field.length - field.endzone), "5": ("fondo der", field.length)},
            {"l": ("banda lejana", 0.0), "c": ("banda cercana", field.width)})


def entry_for(marks: list[dict], to_map: np.ndarray) -> dict:
    h = fit_field(marks, to_map)
    return {"marcas": marks, "h": None if h is None else h.tolist()}


def draw_field(view: np.ndarray, to_field: np.ndarray, scale: float, field: Field) -> None:
    inv = np.linalg.inv(to_field)
    x_lines, y_lines = field_lines(field)
    lines = [((x, 0), (x, field.width)) for _, x in x_lines.values()] + \
            [((0, y), (field.length, y)) for _, y in y_lines.values()]
    center = to_field @ [view.shape[1] / scale / 2, view.shape[0] / scale * 0.7, 1]
    for a, b in lines:
        t = np.linspace(0, 1, 60)[:, None]
        q = np.c_[np.array(a) * (1 - t) + np.array(b) * t, np.ones(60)] @ inv.T
        front = q[:, 2] * center[2] > 0  # descarta lo que queda detrás de la cámara
        pts = np.full((60, 2), np.nan)
        pts[front] = q[front, :2] / q[front, 2:] * scale
        for p, r in zip(pts, pts[1:]):
            if np.all(np.abs([p, r]) < 1e4):  # también falso con NaN
                cv2.line(view, tuple(int(v) for v in p), tuple(int(v) for v in r), VOLT, 1, cv2.LINE_AA)


def averaged(cap: cv2.VideoCapture, idx: int, map_ids: np.ndarray, to_map: np.ndarray, fps: float) -> np.ndarray:
    """Mediana de los 4 s alrededor, llevados a la posición de cámara del frame idx, con más contraste.

    Las líneas están quietas en la cancha y se conservan; los jugadores se mueven y el ruido cambia, y desaparecen.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    base = cap.read()[1]
    first, last = max(0, idx - int(2 * fps)), min(len(map_ids) - 1, idx + int(2 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    step, back, stack = max(1, (last - first) // 24), np.linalg.inv(to_map[idx]), [base]
    for j in range(first, last + 1):
        if not cap.grab():
            break
        if (j - first) % step == 0 and map_ids[j] == map_ids[idx]:
            stack.append(cv2.warpPerspective(cap.retrieve()[1], back @ to_map[j], base.shape[1::-1], dst=base.copy(),
                                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT))
    lab = cv2.cvtColor(np.median(stack, axis=0).astype(np.uint8), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ufa", action="store_true", help="cancha de la UFA, más larga y ancha; solo hace falta la primera vez")
    args = ap.parse_args()
    video = Path(args.video)
    camera, out = video.with_suffix(".camara.npz"), video.with_suffix(".campo.json")
    if not camera.exists():
        raise SystemExit("Falta el seguimiento de cámara: ejecuta antes seguir_camara.py")
    data = np.load(camera)
    map_ids, to_map = data["map_ids"], data["to_map"]
    maps = {str(k): entry_for(v, to_map) for k, v in load_marks(out, map_ids).items()} if out.exists() else {}

    field_type = json.loads(out.read_text()).get("cancha", "wfdf") if maps else "ufa" if args.ufa else "wfdf"
    if args.ufa and field_type != "ufa":
        raise SystemExit(f"{out.name} tiene marcas de una cancha normal. Bórralo para calibrar con las medidas de la UFA")
    field = FIELDS[field_type]
    X_LINES, Y_LINES = field_lines(field)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ids, counts = np.unique(map_ids[map_ids >= 0], return_counts=True)
    idx = int(np.flatnonzero(map_ids == ids[counts.argmax()])[0])  # empieza en el mapa más largo
    mouse = {"x": 0, "y": 0, "click": None}

    def on_mouse(event, x, y, *_):
        mouse["x"], mouse["y"] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["click"] = (x, y)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    sel = {"x": None, "y": None}
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"No se pudo leer el frame {idx}")
        original = frame
        scale, mid = VIEW_W / frame.shape[1], str(map_ids[idx])
        moved = False
        while not moved:
            entry = maps.get(mid, {"marcas": [], "h": None})
            view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if entry["h"] and mid != "-1":
                draw_field(view, np.array(entry["h"]) @ to_map[idx], scale, field)
            for m in entry["marcas"]:
                if m["frame"] == idx:
                    cv2.drawMarker(view, tuple(int(v * scale) for v in m["px"]), VOLT, cv2.MARKER_CROSS, 18, 2)
            left = mouse["x"] > VIEW_W / 2
            view[40:40 + LENS, (10 if left else VIEW_W - LENS - 10):][:, :LENS] = lens(
                frame, mouse["x"] / scale, mouse["y"] / scale)
            names = [X_LINES[sel["x"]][0]] if sel["x"] else []
            names += [Y_LINES[sel["y"]][0]] if sel["y"] else []
            status = "toma sin ubicar, avanza" if mid == "-1" else \
                f"mapa {mid} ({np.mean(map_ids == int(mid)):.0%} del video), {len(entry['marcas'])} marcas, " + \
                ("calibrado" if entry["h"] else "faltan marcas")
            cv2.rectangle(view, (0, 0), (VIEW_W, 36), (25, 15, 11), -1)
            cv2.putText(view, f"{idx / fps:.1f} s | {status} | linea: {' + '.join(names) or 'elige 1-5, l, c'}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(WIN, view)
            key = chr(cv2.waitKey(15) & 0xFF)
            changed = False
            if mouse["click"]:
                px, mouse["click"] = [round(v / scale, 1) for v in mouse["click"]], None
                if names and mid != "-1":
                    entry["marcas"].append({"frame": idx, "px": px, "m": [
                        X_LINES[sel["x"]][1] if sel["x"] else None, Y_LINES[sel["y"]][1] if sel["y"] else None]})
                    sel, changed = {"x": None, "y": None}, True
            elif key in X_LINES:
                sel["x"] = None if sel["x"] == key else key
            elif key in Y_LINES:
                sel["y"] = None if sel["y"] == key else key
            elif key == "p" and mid != "-1":
                frame = original if frame is not original else averaged(cap, idx, map_ids, to_map, fps)
            elif key == "z" and entry["marcas"]:
                entry["marcas"].pop()
                changed = True
            elif key in "bnBN":
                step = int(fps) * (1 if key.islower() else 10) * (1 if key in "nN" else -1)
                idx, moved = int(np.clip(idx + step, 0, len(map_ids) - 1)), True
            elif key == "m":
                done = [int(k) for k, v in maps.items() if v["h"]]
                rest = np.flatnonzero(~np.isin(map_ids, [-1, int(mid), *done]))
                if len(rest):
                    after = rest[rest > idx]
                    idx, moved = int(after[0] if len(after) else rest[0]), True
            elif key in "q\x1b" or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                ready = [int(k) for k, v in maps.items() if v["h"]]
                print(f"Calibrado el {np.mean(np.isin(map_ids, ready)):.0%} del video. Guardado en {out.name}")
                return
            if changed:
                maps[mid] = entry_for(entry["marcas"], to_map)
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps({"cancha": field_type, "mapas": maps}, indent=1))
                tmp.replace(out)


if __name__ == "__main__":
    main()
