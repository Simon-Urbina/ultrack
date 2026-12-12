"""Backend único (FastAPI): API del dashboard, asesor táctico y cola de procesamiento.

Arrancar:  uv run uvicorn ultimate_api.app:app --reload --port 8000
Docs interactivas: http://localhost:8000/docs
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from ultimate_cv.calibration.projector import FieldProjector
from ultimate_cv.db.connection import connect
from ultimate_cv.tactical.advisor import get_or_create_advice
from ultimate_cv.tactical.context import build_context

app = FastAPI(title="Ultimate Vision API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])

# La GPU solo aguanta un video a la vez.
_gpu_lock = threading.Lock()

MAX_FRAMES_PER_REQUEST = 1800  # 30 s a 60 fps


def _query(sql: str, params: tuple = ()) -> list[dict]:
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "processing": _gpu_lock.locked()}


@app.get("/api/matches")
def list_matches() -> list[dict]:
    return _query("SELECT id, title, fps, status, created_at FROM matches ORDER BY created_at DESC")


@app.get("/api/matches/{match_id}")
def get_match(match_id: int) -> dict:
    rows = _query("SELECT m.*, (SELECT MAX(frame_idx) FROM tracking_frames WHERE match_id = m.id) AS last_frame"
                  " FROM matches m WHERE id = %s", (match_id,))
    if not rows:
        raise HTTPException(404, "Partido no encontrado")
    return rows[0]


@app.get("/api/matches/{match_id}/frames")
def get_frames(match_id: int, start: int = 0, end: int | None = None) -> list[dict]:
    end = min(end if end is not None else start + MAX_FRAMES_PER_REQUEST, start + MAX_FRAMES_PER_REQUEST)
    return _query(
        "SELECT frame_idx, timestamp_sec, disc_x, disc_y, players, homography FROM tracking_frames"
        " WHERE match_id = %s AND frame_idx BETWEEN %s AND %s ORDER BY frame_idx",
        (match_id, start, end),
    )


@app.get("/api/matches/{match_id}/events")
def get_events(match_id: int) -> list[dict]:
    return _query("SELECT * FROM game_events WHERE match_id = %s ORDER BY start_frame", (match_id,))


@app.get("/api/matches/{match_id}/advice")
def get_advice(match_id: int) -> list[dict]:
    """Análisis ya cacheados (no llama al LLM): alimentan el carril de alertas del timeline."""
    return _query(
        "SELECT event_id, advice, provider, model, created_at FROM tactical_advice"
        " WHERE match_id = %s AND event_id IS NOT NULL ORDER BY created_at",
        (match_id,),
    )


@app.get("/api/matches/{match_id}/video")
def get_video(match_id: int) -> FileResponse:
    """Sirve el MP4 local con soporte de Range para que el reproductor pueda saltar."""
    path = Path(get_match(match_id)["video_path"])
    if not path.exists():
        raise HTTPException(404, "El archivo de video ya no está en esa ruta")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/events/{event_id}/advice")
def advice(event_id: int) -> dict:
    """Pide al LLM un análisis táctico de un evento. Solo se llama cuando el usuario lo pide."""
    with connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM game_events WHERE id = %s", (event_id,))
        event = cur.fetchone()
        if not event:
            raise HTTPException(404, "Evento no encontrado")
        cur.execute(
            "SELECT players FROM tracking_frames WHERE match_id = %s AND frame_idx = %s",
            (event["match_id"], event["start_frame"]),
        )
        frame = cur.fetchone() or {"players": []}
        ctx = build_context(event, frame, event.get("epv_before"), event.get("epv_after"))
        try:
            adv = get_or_create_advice(conn, event["match_id"], event_id, ctx)
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from e
    return {"advice": adv.text, "provider": adv.provider, "model": adv.model, "tokens_used": adv.tokens_used}


class ProcessRequest(BaseModel):
    video_path: str
    title: str
    light_team: str | None = Field(None, max_length=100)  # camiseta más clara
    dark_team: str | None = Field(None, max_length=100)
    light_attacks: Literal["left", "right"] | None = None  # en el primer punto
    light_score: Literal["left", "right"] | None = None  # su lado en el marcador de la transmisión; left también es arriba


def _run_processing(req: ProcessRequest, projector: FieldProjector) -> None:
    from ultimate_cv.pipeline import process_video

    try:
        process_video(req.video_path, req.title, projector, req.light_team, req.dark_team, req.light_attacks,
                      req.light_score)
    finally:
        _gpu_lock.release()


@app.post("/api/matches/process", status_code=202)
def process(req: ProcessRequest, tasks: BackgroundTasks) -> dict:
    """Encola un video ya calibrado (cámara fija o móvil). El progreso se ve en matches.status."""
    video = Path(req.video_path)
    if not video.exists():
        raise HTTPException(400, "No existe el video")
    try:
        projector = FieldProjector.load(video)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e)) from e
    if not _gpu_lock.acquire(blocking=False):
        raise HTTPException(409, "Ya hay un video procesándose")
    tasks.add_task(_run_processing, req, projector)
    return {"queued": True}
