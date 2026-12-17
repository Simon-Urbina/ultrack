"""Conexión a PostgreSQL local y escritura masiva con COPY (psycopg 3)."""
from __future__ import annotations

import json
from collections.abc import Iterable

import psycopg

from ultimate_cv.config import settings


def connect() -> psycopg.Connection:
    return psycopg.connect(settings.database_url)


def create_match(conn: psycopg.Connection, title: str, video_path: str, fps: float, homography_json: str | None,
                 team_a: str | None = None, team_b: str | None = None, field_type: str = "wfdf") -> int:
    row = conn.execute(
        "INSERT INTO matches (title, video_path, fps, homography_matrix, team_a_name, team_b_name, field_type, status) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, 'processing') RETURNING id",
        (title, video_path, fps, homography_json, team_a, team_b, field_type),
    ).fetchone()
    conn.commit()
    return row[0]


def copy_tracking_frames(conn: psycopg.Connection, match_id: int, rows: Iterable[tuple]) -> None:
    """rows: (frame_idx, timestamp_sec, disc_x, disc_y, players_list, homography); esta última solo con cámara móvil."""
    with conn.cursor() as cur:
        with cur.copy(
            "COPY tracking_frames (match_id, frame_idx, timestamp_sec, disc_x, disc_y, players, homography) FROM STDIN"
        ) as copy:
            for frame_idx, ts, dx, dy, players, h in rows:
                copy.write_row((match_id, frame_idx, ts, dx, dy, json.dumps(players), json.dumps(h) if h else None))
    conn.commit()


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def insert_events(conn: psycopg.Connection, match_id: int, events) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO game_events (match_id, event_type, throw_type, team, thrower_track_id, receiver_track_id,"
            " start_frame, end_frame, origin_x, origin_y, dest_x, dest_y, distance_meters, flight_time_sec, yards_gained_m)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            [
                (match_id, e.event_type, e.throw_type, e.team, e.thrower_track_id, e.receiver_track_id,
                 e.start_frame, e.end_frame, *(e.origin or (None, None)), *(e.dest or (None, None)),
                 _round(e.distance_meters, 2), _round(e.flight_time_sec, 3), _round(e.yards_gained_m, 2))
                for e in events
            ],
        )
    conn.commit()


def fix_goal(conn: psycopg.Connection, match_id: int, start_frame: int, team: str, new_team: str | None) -> None:
    """Pasa a new_team el gol guardado, o lo quita si es None: queda como pase si alguien lo lanzó."""
    where = "match_id = %s AND event_type = 'goal' AND start_frame = %s AND team = %s"
    if new_team:
        conn.execute(f"UPDATE game_events SET team = %s WHERE {where}", (new_team, match_id, start_frame, team))
    else:
        conn.execute(f"UPDATE game_events SET event_type = 'pass' WHERE {where} AND thrower_track_id IS NOT NULL",
                     (match_id, start_frame, team))
        conn.execute(f"DELETE FROM game_events WHERE {where}", (match_id, start_frame, team))
    conn.commit()


def set_sides(conn: psycopg.Connection, match_id: int, sides: list[tuple[int, str]]) -> None:
    conn.execute("UPDATE matches SET sides = %s WHERE id = %s", (json.dumps(sides), match_id))
    conn.commit()


def set_status(conn: psycopg.Connection, match_id: int, status: str) -> None:
    conn.execute("UPDATE matches SET status = %s WHERE id = %s", (status, match_id))
    conn.commit()
