import { HUCK_MIN_M } from "./geometry";
import type { Call, GameEvent, MatchData } from "./types";

export const EPV_ALERT_DROP = 0.3; // caída de EPV que merece revisión aunque aún no haya análisis IA

export interface Possession { team: "A" | "B"; startFrame: number; endFrame: number; passes: number; outcome: "goal" | "turnover" | "open" }

export function possessions(events: GameEvent[]): Possession[] {
  const out: Possession[] = [];
  for (const e of [...events].sort((a, b) => a.start_frame - b.start_frame)) {
    if (!e.team || e.event_type === "pull") continue;
    let cur = out[out.length - 1];
    if (!cur || cur.team !== e.team || cur.outcome !== "open") {
      const prev = out[out.length - 1]; // tras un turnover la posesión rival empieza al recuperar el disco
      cur = { team: e.team, startFrame: prev?.outcome === "turnover" ? prev.endFrame : e.start_frame, endFrame: e.end_frame, passes: 0, outcome: "open" };
      out.push(cur);
    }
    cur.endFrame = Math.max(cur.endFrame, e.end_frame);
    if (isPass(e)) cur.passes++;
    if (e.event_type === "turnover") cur.outcome = "turnover";
    if (e.event_type === "goal") cur.outcome = "goal";
  }
  return out;
}

const CALLS: GameEvent["event_type"][] = ["foul", "pick", "travel", "violation", "offsides", "injury", "call"] satisfies Call[];
export const isCall = (e: GameEvent) => CALLS.includes(e.event_type);
/** Un gol es un pase que se atrapa en la endzone. */
export const isPass = (e: GameEvent) => e.event_type === "pass" || e.event_type === "goal";
export const isHuck = (e: GameEvent) => isPass(e) && (e.distance_meters ?? 0) >= HUCK_MIN_M;

export function isAlert(e: GameEvent, data: MatchData) {
  const drop = (e.epv_before ?? 0) - (e.epv_after ?? 0);
  return e.id in data.advice || (e.epv_before != null && e.epv_after != null && drop >= EPV_ALERT_DROP);
}

/** Último evento lanzado en o antes del frame actual. */
export function eventAt(events: GameEvent[], frame: number): GameEvent | undefined {
  let best: GameEvent | undefined;
  for (const e of events) if (e.start_frame <= frame && (!best || e.start_frame >= best.start_frame)) best = e;
  return best;
}

/** EPV vigente: el del destino del último pase completado, o el del origen si el disco está en el aire. */
export function epvAt(events: GameEvent[], frame: number): { value: number | null; team: "A" | "B" | null } {
  const e = eventAt(events.filter((x) => !isCall(x)), frame);
  if (!e) return { value: null, team: null };
  const inFlight = frame < e.end_frame;
  if (e.event_type === "pull" && inFlight) return { value: null, team: null };
  if ((e.event_type === "turnover" || e.event_type === "pull") && !inFlight) return { value: null, team: e.team === "A" ? "B" : "A" }; // EPV del rival aún sin calcular
  return { value: inFlight ? e.epv_before : e.epv_after, team: e.team };
}

export const THROW_LABEL: Record<string, string> = {
  backhand: "Backhand", forehand: "Forehand", hammer: "Hammer", scoober: "Scoober", pull: "Pull",
};
export const EVENT_LABEL: Record<GameEvent["event_type"], string> = {
  pass: "Pase", turnover: "Turnover", goal: "Gol", pull: "Pull",
  foul: "Falta", pick: "Pick", travel: "Travel", violation: "Violación", offsides: "Offside", injury: "Lesión", call: "Llamada",
};
