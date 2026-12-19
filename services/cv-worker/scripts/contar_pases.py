"""Cuenta a mano los pases y turnovers de un tramo de un partido, y los compara con lo que detectó el proceso.

Uso:
  uv run python services/cv-worker/scripts/contar_pases.py <parte del nombre del video> --desde 12:30 --hasta 18:00
  uv run python services/cv-worker/scripts/contar_pases.py <parte del nombre del video> --comparar

Mientras se ve el video:
  p           pase completo (en el instante en que alguien lo recibe)
  t           turnover (cuando el disco cae, sale o lo toma el rival)
  espacio     pausa
  + y -       más rápido o más lento
  r           borra la última marca
  q o Esc     salir (se guarda en cada marca; la próxima vez sigue donde quedó)

Las marcas quedan en data/conteo/<video>.json. --comparar las cruza con los eventos del partido en la base,
con TOLERANCIA_SEC de margen.
"""
import argparse
import json
from pathlib import Path

import cv2

from ultimate_cv.config import REPO_ROOT
from ultimate_cv.ui import VOLT

OUT = REPO_ROOT / "data" / "conteo"
WIN = "Ultrack - contar pases"
VIEW_W = 1600
TOLERANCIA_SEC = 3.0
KINDS = {ord("p"): "pass", ord("t"): "turnover"}


def seconds(text: str) -> float:
    m, _, s = text.rpartition(":")
    return int(m or 0) * 60 + float(s)


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


assert seconds("12:30") == 750 and seconds("45") == 45 and clock(750) == "12:30.0"


def match(hand: list[float], found: list[float], tol: float = TOLERANCIA_SEC) -> int:
    """Cuántas marcas a mano tienen un evento detectado a menos de tol segundos (cada evento sirve una vez)."""
    free, hits = sorted(found), 0
    for t in sorted(hand):
        near = [f for f in free if abs(f - t) <= tol]
        if near:
            free.remove(min(near, key=lambda f: abs(f - t)))
            hits += 1
    return hits


assert match([10, 20, 30], [11, 19.5, 60]) == 2 and match([10, 11], [10.5]) == 1


def video_path(part: str) -> Path:
    found = sorted(p for p in (REPO_ROOT / "data" / "videos").glob("*/*/*.mp4") if part in p.stem)
    if len(found) != 1:
        raise SystemExit(f"'{part}' coincide con {len(found)} videos: {[p.stem for p in found]}")
    return found[0]


def count(video: Path, start: float, end: float, out: Path) -> None:
    """Un solo tramo por partido: si ya hay conteo, sigue donde quedó (el --desde de esa vez ya no importa)."""
    data = json.loads(out.read_text()) if out.exists() else {"desde": start, "hasta": start, "marcas": []}
    marks, t = data["marcas"], data["hasta"]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    speed, paused, frame = 1.0, False, None
    while t < end:
        if not paused or frame is None:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        view = cv2.resize(frame, None, fx=VIEW_W / frame.shape[1], fy=VIEW_W / frame.shape[1], interpolation=cv2.INTER_AREA)
        n = {k: sum(m[1] == k for m in marks) for k in KINDS.values()}
        cv2.rectangle(view, (0, 0), (VIEW_W, 36), (25, 15, 11), -1)
        cv2.putText(view, f"{clock(t)} / {clock(end)}  x{speed:g}{'  PAUSA' if paused else ''} | pases {n['pass']}  "
                    f"turnovers {n['turnover']} | p=pase  t=turnover  espacio=pausa  +/-=velocidad  r=borrar  q=salir",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if marks and 0 <= t - marks[-1][0] < 1:
            cv2.putText(view, "PASE" if marks[-1][1] == "pass" else "TURNOVER", (VIEW_W // 2 - 80, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, VOLT, 3)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(max(1, int(1000 / fps / speed))) & 0xFF
        if key in KINDS:
            marks.append([round(t, 2), KINDS[key]])
        elif key == ord("r") and marks:
            marks.pop()
        elif key == ord(" "):
            paused = not paused
            continue
        elif key in (ord("+"), ord("-")):
            speed = min(max(speed * (1.5 if key == ord("+") else 1 / 1.5), 0.25), 4)
            continue
        elif key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        else:
            continue
        data["hasta"] = t
        out.write_text(json.dumps(data, indent=0))
    data["hasta"] = min(t, end)  # lo que no se vio no cuenta
    out.write_text(json.dumps(data, indent=0))
    cap.release()
    cv2.destroyAllWindows()
    print(f"Guardado en {out}: {len(marks)} marcas entre {clock(data['desde'])} y {clock(data['hasta'])}")


def compare(video: Path, out: Path) -> None:
    from ultimate_cv.db.connection import connect

    data = json.loads(out.read_text())
    with connect() as conn:
        row = conn.execute("SELECT id, fps FROM matches WHERE status = 'done' AND video_path LIKE %s ORDER BY id DESC LIMIT 1",
                           (f"%{video.name}",)).fetchone()
        if row is None:
            raise SystemExit(f"{video.stem} no está procesado")
        match_id, fps = row
        events = conn.execute("SELECT event_type, end_frame FROM game_events WHERE match_id = %s AND event_type IN ('pass', 'turnover')"
                              " AND end_frame BETWEEN %s AND %s", (match_id, data["desde"] * fps, data["hasta"] * fps)).fetchall()
    print(f"Partido {match_id}, de {clock(data['desde'])} a {clock(data['hasta'])}:")
    for kind, name in (("pass", "pases"), ("turnover", "turnovers")):
        hand = [t for t, k in data["marcas"] if k == kind]
        found = [f / fps for k, f in events if k == kind]
        hits = match(hand, found)
        print(f"  {name}: contados {len(hand)}, detectados {len(found)}, coinciden {hits}"
              f" ({hits / len(hand):.0%} de los contados)" if hand else f"  {name}: contados 0, detectados {len(found)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="parte del nombre del video, p. ej. mooncatchers_dig")
    ap.add_argument("--desde", default="0:00")
    ap.add_argument("--hasta", default="999:00")
    ap.add_argument("--comparar", action="store_true", help="compara lo ya contado con lo detectado")
    args = ap.parse_args()
    video = video_path(args.video)
    out = OUT / f"{video.stem}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.comparar:
        compare(video, out)
    else:
        count(video, seconds(args.desde), seconds(args.hasta), out)


if __name__ == "__main__":
    main()
