import type { GameEvent, MatchData, MatchSummary, TrackingFrame } from "./types";

const CHUNK = 1800; // igual que MAX_FRAMES_PER_REQUEST del backend

async function get<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `${r.status} ${r.statusText}`);
  return r.json();
}

export const health = () => get<{ ok: boolean; processing: boolean }>("/api/health");
export const listMatches = () => get<MatchSummary[]>("/api/matches");

export async function loadMatch(id: number): Promise<MatchData> {
  const [m, events, adviceRows] = await Promise.all([
    get<Record<string, any>>(`/api/matches/${id}`),
    get<GameEvent[]>(`/api/matches/${id}/events`),
    get<{ event_id: number; advice: string }[]>(`/api/matches/${id}/advice`),
  ]);
  // shortcut: descarga todos los frames de golpe; para partidos largos convendrá paginar según el playhead.
  const frames: TrackingFrame[] = [];
  for (let start = 0; ; start += CHUNK + 1) {
    const chunk = await get<TrackingFrame[]>(`/api/matches/${id}/frames?start=${start}&end=${start + CHUNK}`);
    if (!chunk.length) break;
    frames.push(...chunk.map((f) => ({ ...f, timestamp_sec: Number(f.timestamp_sec),
      disc_x: f.disc_x == null ? null : Number(f.disc_x), disc_y: f.disc_y == null ? null : Number(f.disc_y) })));
  }
  const num = (v: unknown) => (v == null ? null : Number(v)); // NUMERIC llega como string
  const fps = Number(m.fps);
  return {
    id, title: m.title, fps,
    durationSec: frames.length ? frames[frames.length - 1].timestamp_sec : 0,
    teamA: m.team_a_name ?? "Equipo A", teamB: m.team_b_name ?? "Equipo B",
    homography: m.homography_matrix ?? null, frameSize: null,
    videoUrl: `/api/matches/${id}/video`,
    frames,
    events: events.map((e) => ({ ...e, origin_x: num(e.origin_x), origin_y: num(e.origin_y), dest_x: num(e.dest_x),
      dest_y: num(e.dest_y), distance_meters: num(e.distance_meters), flight_time_sec: num(e.flight_time_sec),
      epv_before: num(e.epv_before), epv_after: num(e.epv_after) })),
    advice: Object.fromEntries(adviceRows.map((a) => [a.event_id, a.advice])),
  };
}

export const requestAdvice = (eventId: number) =>
  get<{ advice: string; provider: string; model: string }>(`/api/events/${eventId}/advice`, { method: "POST" });
