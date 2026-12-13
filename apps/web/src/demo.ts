// Partido sintético para ver el dashboard sin videos ni base de datos.
// shortcut: jugadas guionadas a mano; se reemplaza en cuanto haya un partido procesado en PostgreSQL.
import { FIELD_L, FIELD_W, homographyFrom4 } from "./geometry";
import type { GameEvent, MatchData, PlayerPos, Team, TrackingFrame } from "./types";

const FPS = 30;
type Pt = [number, number];

// Cadena de posesiones: [jugador que recibe, punto de recepción, tipo de lanzamiento que lo alcanzó].
const CHAIN: [number, Pt, string | null][] = [
  [1, [20, 18], null],
  [2, [31, 8], "backhand"],
  [3, [40, 25], "forehand"],
  [4, [74, 12], "backhand"],   // huck
  [5, [81, 27], "forehand"],
  [12, [88, 17], "hammer"],    // intercepción de B: turnover
  [13, [77, 7], "backhand"],
  [14, [65, 23], "forehand"],
  [15, [38, 14], "backhand"],  // huck
  [16, [27, 29], "scoober"],
  [17, [9, 19], "forehand"],   // gol en la endzone izquierda
];

const teamOf = (id: number): "A" | "B" => (id < 10 ? "A" : "B");
const dirOf = (t: "A" | "B") => (t === "A" ? 1 : -1); // A ataca hacia x=100, B hacia x=0
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const epv = (team: "A" | "B", x: number) => {
  const adv = team === "A" ? x : FIELD_L - x;
  return 0.05 + 0.85 / (1 + Math.exp(-(adv - 62) / 11));
};

interface Hold { id: number; pt: Pt; catchT: number; releaseT: number; flight: number; type: string | null }

function schedule(): Hold[] {
  const holds: Hold[] = [];
  let t = 0.8;
  CHAIN.forEach(([id, pt, type], i) => {
    const prev = holds[i - 1];
    const flight = prev ? 0.35 + Math.hypot(pt[0] - prev.pt[0], pt[1] - prev.pt[1]) / 16 : 0;
    const catchT = prev ? prev.releaseT + flight : t;
    holds.push({ id, pt, catchT, releaseT: catchT + (i === 0 ? 1.6 : 2.3), flight, type });
  });
  return holds;
}

const OFFSETS: Pt[] = [[-4, 0], [7, -11], [10, 10], [17, -4], [23, 7], [29, -13], [31, 13]];

export function buildDemo(): MatchData {
  const holds = schedule();
  const last = holds[holds.length - 1];
  const durationSec = last.releaseT + 2.5;
  const frames: TrackingFrame[] = [];

  for (let f = 0; f < Math.round(durationSec * FPS); f++) {
    const t = f / FPS;
    // Disco: en mano del poseedor o interpolado en vuelo con una curva suave.
    let disc: Pt = holds[0].pt;
    let holder: number | null = null;
    for (let i = 0; i < holds.length; i++) {
      const h = holds[i];
      if (t >= h.catchT && t <= h.releaseT) { disc = h.pt; holder = h.id; break; }
      const nx = holds[i + 1];
      if (nx && t > h.releaseT && t < nx.catchT) {
        const u = (t - h.releaseT) / nx.flight;
        const e = u * u * (3 - 2 * u);
        disc = [h.pt[0] + (nx.pt[0] - h.pt[0]) * e, h.pt[1] + (nx.pt[1] - h.pt[1]) * e + Math.sin(u * Math.PI) * 2.2];
        break;
      }
      if (i === holds.length - 1 && t > h.releaseT) { disc = h.pt; holder = h.id; }
    }
    const offense: "A" | "B" = t < holds[5].catchT ? "A" : "B";
    const d = dirOf(offense);

    const pos: Record<number, Pt> = {};
    const offIds = offense === "A" ? [1, 2, 3, 4, 5, 6, 7] : [11, 12, 13, 14, 15, 16, 17];
    const defIds = offense === "A" ? [11, 12, 13, 14, 15, 16, 17] : [1, 2, 3, 4, 5, 6, 7];
    offIds.forEach((id, k) => {
      const [ox, oy] = OFFSETS[k];
      let p: Pt = [disc[0] + ox * d + Math.sin(t * 0.9 + id) * 1.6, disc[1] * 0.4 + 11 + oy * 0.9 + Math.cos(t * 0.7 + id * 2) * 1.4];
      p = pin(id, t, p, holds);
      pos[id] = [clamp(p[0], 0.5, FIELD_L - 0.5), clamp(p[1], 0.5, FIELD_W - 0.5)];
    });
    defIds.forEach((id, k) => {
      const mark = pos[offIds[k]];
      let p: Pt = [mark[0] + 1.6 * d, mark[1] + (k % 2 ? 1 : -1) * 0.9 + Math.sin(t * 1.3 + id) * 0.5];
      p = pin(id, t, p, holds);
      pos[id] = [clamp(p[0], 0.5, FIELD_L - 0.5), clamp(p[1], 0.5, FIELD_W - 0.5)];
    });

    const players: PlayerPos[] = Object.entries(pos).map(([id, [x, y]]) => ({
      id: Number(id), team: teamOf(Number(id)) as Team, x, y, has_disc: Number(id) === holder,
    }));
    frames.push({ frame_idx: f, timestamp_sec: t, disc_x: disc[0], disc_y: disc[1], players });
  }

  const events: GameEvent[] = [];
  let id = 1;
  for (let i = 1; i < holds.length; i++) {
    const a = holds[i - 1], b = holds[i];
    const team = teamOf(a.id);
    const isTurn = teamOf(b.id) !== team;
    const isGoal = i === holds.length - 1;
    const dist = Math.hypot(b.pt[0] - a.pt[0], b.pt[1] - a.pt[1]);
    events.push({
      id: id++, event_type: isTurn ? "turnover" : isGoal ? "goal" : "pass", throw_type: b.type, team,
      thrower_track_id: a.id, receiver_track_id: isTurn ? null : b.id,
      start_frame: Math.round(a.releaseT * FPS), end_frame: Math.round(b.catchT * FPS),
      origin_x: a.pt[0], origin_y: a.pt[1], dest_x: b.pt[0], dest_y: b.pt[1],
      distance_meters: dist, flight_time_sec: b.flight, yards_gained_m: (b.pt[0] - a.pt[0]) * dirOf(team as "A" | "B"),
      epv_before: epv(team, a.pt[0]), epv_after: isTurn ? 0 : isGoal ? 1 : epv(team, b.pt[0]),
    });
  }

  const huckA = events.find((e) => e.thrower_track_id === 3)!;
  const turn = events.find((e) => e.event_type === "turnover")!;
  const pc = (v: number | null) => `${((v ?? 0) * 100).toFixed(0)} %`;
  const advice: Record<number, string> = {
    [huckA.id]:
      `Huck de ${huckA.distance_meters!.toFixed(0)} m con el defensor del receptor a 1,8 m. La probabilidad de gol sube de ${pc(huckA.epv_before)} a ${pc(huckA.epv_after)}: buena decisión. El stack quedó cargado del lado del forehand; abrir el carril del backhand habría dado una segunda opción profunda.`,
    [turn.id]:
      `Hammer forzado a ${(FIELD_L - turn.dest_x!).toFixed(0)} m de la línea de fondo con 3 defensores en el carril. Se pierde una probabilidad de gol de ${pc(turn.epv_before)}. Con el handler libre a 6 m (#1), el swing al centro conservaba la posesión con una probabilidad parecida.`,
  };

  // Cámara lateral elevada simulada (1280x720): esquinas de la cancha en píxeles.
  const px: Pt[] = [[250, 168], [1030, 168], [1246, 604], [34, 604]];
  const m: Pt[] = [[0, 0], [FIELD_L, 0], [FIELD_L, FIELD_W], [0, FIELD_W]];

  return {
    id: "demo", title: "Partido de ejemplo", fps: FPS, durationSec,
    teamA: "Cóndores", teamB: "Jaguares",
    homography: homographyFrom4(px, m), frameSize: { w: 1280, h: 720 }, videoUrl: null, field: "wfdf", sides: [[0, "right"]],
    frames, events, advice,
  };
}

/** Lleva al jugador hacia su punto de recepción/lanzamiento cuando le toca tener el disco. */
function pin(id: number, t: number, p: Pt, holds: Hold[]): Pt {
  let best = p, bestW = 0;
  for (const h of holds) {
    if (h.id !== id) continue;
    let w = 0;
    if (t >= h.catchT && t <= h.releaseT) w = 1;
    else if (t < h.catchT) w = clamp(1 - (h.catchT - t) / 2.2, 0, 1);
    else w = clamp(1 - (t - h.releaseT) / 1.5, 0, 1);
    if (w > bestW) { bestW = w; best = [p[0] + (h.pt[0] - p[0]) * w, p[1] + (h.pt[1] - p[1]) * w]; }
  }
  return best;
}
