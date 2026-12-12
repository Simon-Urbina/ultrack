"""Serializa el estado de una jugada a un JSON compacto para el LLM (pocos tokens)."""
from __future__ import annotations


def build_context(event: dict, frame: dict, epv_before: float | None = None, epv_after: float | None = None) -> dict:
    """event: fila de game_events; frame: fila de tracking_frames en el instante del lanzamiento."""
    r = lambda v: None if v is None else round(float(v), 1)  # noqa: E731
    players = frame.get("players", [])
    return {
        "evento": event["event_type"],
        "tipo_lanzamiento": event.get("throw_type"),
        "equipo_atacante": event.get("team"),
        "origen": [r(event["origin_x"]), r(event["origin_y"])],
        "destino": [r(event["dest_x"]), r(event["dest_y"])],
        "distancia_m": r(event.get("distance_meters")),
        "epv_antes": epv_before,
        "epv_despues": epv_after,
        "ataque": [[r(p["x"]), r(p["y"])] for p in players if p.get("team") == event.get("team")],
        "defensa": [[r(p["x"]), r(p["y"])] for p in players if p.get("team") not in (event.get("team"), "?")],
    }
