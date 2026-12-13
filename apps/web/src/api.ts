import type { GameEvent, MatchData, MatchSummary, TrackingFrame } from "./types";

export const CHUNK = 1800; // frames por petición; el backend no admite más

async function get<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status} ${r.statusText}`);
  return r.json();
}

export const health = () => get<{ ok: boolean; processing: boolean }>("/api/health");
export const listMatches = () => get<MatchSummary[]>("/api/matches");

const num = (v: unknown) => (v == null ? null : Number(v)); // NUMERIC llega como string

export async function loadFrames(id: number, chunk: number): Promise<TrackingFrame[]> {
  const start = chunk * CHUNK;
  const rows = await get<TrackingFrame[]>(`/api/matches/${id}/frames?start=${start}&end=${start + CHUNK - 1}`);
  return rows.map((f) => ({ ...f, timestamp_sec: Number(f.timestamp_sec), disc_x: num(f.disc_x), disc_y: num(f.disc_y) }));
}

/** Sin frames: useFrames los trae por bloques según el punto de reproducción. */
export async function loadMatch(id: number): Promise<MatchData> {
  const [m, events, adviceRows] = await Promise.all([
    get<Record<string, any>>(`/api/matches/${id}`),
    get<GameEvent[]>(`/api/matches/${id}/events`),
    get<{ event_id: number; advice: string }[]>(`/api/matches/${id}/advice`),
  ]);
  const fps = Number(m.fps);
  return {
    id, title: m.title, fps,
    durationSec: (m.last_frame ?? 0) / fps,
    teamA: m.team_a_name ?? "Equipo A", teamB: m.team_b_name ?? "Equipo B",
    homography: m.homography_matrix ?? null, frameSize: null,
    videoUrl: `/api/matches/${id}/video`,
    field: m.field_type,
    sides: m.sides ?? null,
    frames: [],
    events: events.map((e) => ({ ...e, origin_x: num(e.origin_x), origin_y: num(e.origin_y), dest_x: num(e.dest_x),
      dest_y: num(e.dest_y), distance_meters: num(e.distance_meters), flight_time_sec: num(e.flight_time_sec), yards_gained_m: num(e.yards_gained_m),
      epv_before: num(e.epv_before), epv_after: num(e.epv_after) })),
    advice: Object.fromEntries(adviceRows.map((a) => [a.event_id, a.advice])),
  };
}

export const requestAdvice = (eventId: number) =>
  get<{ advice: string; provider: string; model: string }>(`/api/events/${eventId}/advice`, { method: "POST" });
