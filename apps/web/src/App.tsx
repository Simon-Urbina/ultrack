import { useEffect, useMemo, useState, type ReactNode } from "react";
import { epvAt, eventAt } from "./analysis";
import { health, listMatches, loadMatch } from "./api";
import { AdvisorPanel } from "./components/AdvisorPanel";
import { TacticalBoard } from "./components/TacticalBoard";
import { Timeline } from "./components/Timeline";
import { VideoStage } from "./components/VideoStage";
import { Wordmark } from "./components/Logo";
import { buildDemo } from "./demo";
import { fmtClock, HUCK_MIN_M } from "./geometry";
import type { GameEvent, MatchData, MatchSummary } from "./types";
import { useFrames } from "./useFrames";
import { usePlayback } from "./usePlayback";

const RATES = [0.25, 0.5, 1, 2];

export default function App() {
  const demo = useMemo(buildDemo, []);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [matches, setMatches] = useState<MatchSummary[]>([]);
  const [source, setSource] = useState<"demo" | number>("demo");
  const [match, setMatch] = useState<MatchData>(demo);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [video, setVideo] = useState<HTMLVideoElement | null>(null);

  useEffect(() => {
    health().then(() => { setApiOnline(true); return listMatches().then(setMatches); }).catch(() => setApiOnline(false));
  }, []);

  useEffect(() => {
    setLoadError(null);
    setVideo(null);
    if (source === "demo") { setMatch(demo); return; }
    loadMatch(source).then(setMatch).catch((e) => { setLoadError(String(e.message ?? e)); setSource("demo"); });
  }, [source, demo]);

  const pb = usePlayback(match.durationSec, match.videoUrl ? video : null);
  const data = useFrames(match, pb.time, setLoadError);
  const frameIdx = useMemo(() => frameIndexAt(data, pb.time), [data, pb.time]);
  const frame = data.frames[frameIdx];
  const curFrame = frame?.frame_idx ?? Math.round(pb.time * data.fps);
  const event = eventAt(data.events, curFrame);
  const epv = epvAt(data.events, curFrame);

  // ?t=12.5 en la URL abre el partido en ese segundo (para compartir una jugada).
  const { seek } = pb;
  useEffect(() => {
    const t = Number(new URLSearchParams(window.location.search).get("t"));
    if (t > 0) seek(t);
  }, [match, seek]);

  const goals = useMemo(() => {
    const g = { A: 0, B: 0 };
    for (const e of data.events) if (e.event_type === "goal" && e.team && e.end_frame <= curFrame) g[e.team]++;
    return g;
  }, [data.events, curFrame]);

  const select = (e: GameEvent) => pb.seek((e.start_frame + 0.5) / data.fps);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === "Space") { e.preventDefault(); pb.toggle(); }
      if (e.code === "ArrowLeft") pb.seek(pb.time - (e.shiftKey ? 1 / data.fps : 5));
      if (e.code === "ArrowRight") pb.seek(pb.time + (e.shiftKey ? 1 / data.fps : 5));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pb, data.fps]);

  return (
    <div className="flex h-full flex-col bg-bg">
      <header className="flex h-14 shrink-0 items-center gap-5 border-b border-line bg-panel px-4">
        <Wordmark />
        <div className="h-6 w-px bg-line" />
        <select value={String(source)} onChange={(e) => setSource(e.target.value === "demo" ? "demo" : Number(e.target.value))}
          aria-label="Partido"
          className="max-w-[260px] rounded-md border border-line bg-bg px-2.5 py-1.5 text-[12px] text-gray-200 hover:border-gray-600">
          <option value="demo">{demo.title}</option>
          {matches.map((m) => <option key={m.id} value={m.id} disabled={m.status !== "done"}>{m.title} ({m.status})</option>)}
        </select>
        <ScoreBug teamA={data.teamA} teamB={data.teamB} goals={goals} possession={epv.team} />
        {loadError && <span className="text-[12px] text-danger">No se pudo cargar el partido: {loadError}</span>}
        <div className="ml-auto flex items-center gap-2">
          <Telemetry k="TC" v={fmtClock(pb.time)} />
          <Telemetry k="FRAME" v={String(curFrame).padStart(6, "0")} />
          <Telemetry k="FPS" v={data.fps.toFixed(0)} />
          <span className="ml-2 flex items-center gap-1.5 rounded-md border border-line px-2 py-1 text-[11px] text-gray-400">
            <span className={`h-1.5 w-1.5 rounded-full ${apiOnline ? "bg-volt shadow-[0_0_6px_#d4ff3a]" : apiOnline === false ? "bg-danger" : "bg-gray-500"}`} />
            {apiOnline ? "API local" : apiOnline === false ? "API desconectada" : "API …"}
          </span>
        </div>
      </header>

      <main className="grid min-h-0 flex-1 gap-px overflow-y-auto bg-line xl:overflow-hidden xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)_340px] xl:grid-rows-[minmax(0,1fr)_auto]">
        <Panel title="Video · tracking" meta={data.videoUrl ? "overlay H⁻¹" : "cámara simulada"} accent>
          <div className="flex h-full flex-col">
            <div className="min-h-0 flex-1"><VideoStage data={data} frameIdx={frameIdx} onVideo={setVideo} /></div>
            <Transport pb={pb} duration={data.durationSec} />
          </div>
        </Panel>
        <Panel title="Pizarra táctica · 100 × 37 m" meta={`${frame?.players.length ?? 0} jugadores`}>
          <div className="flex h-full flex-col">
            <div className="min-h-0 flex-1"><TacticalBoard data={data} frame={frame} /></div>
            <TeamStats data={data} curFrame={curFrame} />
          </div>
        </Panel>
        <div className="min-h-0 bg-panel xl:row-span-2 xl:row-start-1 xl:col-start-3">
          <AdvisorPanel data={data} epv={epv} event={event} onSelect={select}
            onAdvice={(id, text) => setMatch((d) => ({ ...d, advice: { ...d.advice, [id]: text } }))} />
        </div>
        <div className="bg-panel xl:col-span-2 h-[190px]">
          <Timeline data={data} time={pb.time} selectedId={event?.id ?? null} onSeek={pb.seek} onSelect={select} />
        </div>
      </main>
    </div>
  );
}

/** Índice del último frame con frame_idx <= t·fps (búsqueda binaria; los frames vienen ordenados).
 *  -1 si ese tramo aún no se ha descargado: mejor no dibujar nada que posiciones de otro momento. */
function frameIndexAt(data: MatchData, t: number): number {
  const target = Math.floor(t * data.fps + 1e-6);
  let lo = 0, hi = data.frames.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (data.frames[mid].frame_idx <= target) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans >= 0 && target - data.frames[ans].frame_idx <= data.fps ? ans : -1;
}

function Panel({ title, meta, accent, children }: { title: string; meta?: string; accent?: boolean; children: ReactNode }) {
  return (
    <section className="flex h-[420px] flex-col bg-panel xl:h-auto xl:min-h-0">
      <div className="flex h-9 shrink-0 items-center justify-between border-b border-line px-3">
        <span className="flex items-center gap-2">
          <span className={`h-3 w-[3px] rounded-full ${accent ? "bg-volt" : "bg-gray-600"}`} />
          <span className="label">{title}</span>
        </span>
        {meta && <span className="num text-[10px] text-muted">{meta}</span>}
      </div>
      <div className="min-h-0 flex-1">{children}</div>
    </section>
  );
}

const Telemetry = ({ k, v }: { k: string; v: string }) => (
  <span className="num rounded-md border border-line bg-bg px-2 py-1 text-[12px]">
    <span className="mr-1.5 text-[9px] tracking-wider text-muted">{k}</span><span className="text-gray-100">{v}</span>
  </span>
);

/** Comparativa por equipo hasta el instante actual, estilo hoja de estadísticas. */
function TeamStats({ data, curFrame }: { data: MatchData; curFrame: number }) {
  const st = { A: { pases: 0, hucks: 0, to: 0, dist: 0 }, B: { pases: 0, hucks: 0, to: 0, dist: 0 } };
  for (const e of data.events) {
    if (!e.team || e.end_frame > curFrame) continue;
    const t = st[e.team];
    if (e.event_type === "pass") { t.pases++; t.dist += e.distance_meters ?? 0; if ((e.distance_meters ?? 0) >= HUCK_MIN_M) t.hucks++; }
    if (e.event_type === "turnover") t.to++;
  }
  const rows: [string, (t: typeof st.A) => string][] = [
    ["Pases completados", (t) => String(t.pases)],
    ["Hucks", (t) => String(t.hucks)],
    ["Turnovers", (t) => String(t.to)],
    ["Distancia media", (t) => (t.pases ? `${(t.dist / t.pases).toFixed(1)} m` : "—")],
  ];
  return (
    <div className="grid shrink-0 grid-cols-4 border-t border-line">
      {rows.map(([k, f]) => (
        <div key={k} className="border-r border-line px-3 py-2 last:border-r-0">
          <div className="text-[9px] uppercase tracking-wider text-muted">{k}</div>
          <div className="mt-0.5 flex items-baseline justify-between display text-[20px] font-bold leading-none">
            <span className="text-team-a">{f(st.A)}</span><span className="text-team-b">{f(st.B)}</span>
          </div>
        </div>
      ))}
    </div>
  );
}

/** Marcador estilo transmisión: puntos del equipo y quién tiene el disco. */
function ScoreBug({ teamA, teamB, goals, possession }: { teamA: string; teamB: string; goals: { A: number; B: number }; possession: "A" | "B" | null }) {
  const side = (t: "A" | "B", name: string) => (
    <span className={`flex items-center gap-2 px-3 ${t === "B" ? "flex-row-reverse" : ""}`}>
      <span className="h-6 w-1 rounded-full" style={{ background: t === "A" ? "var(--color-team-a)" : "var(--color-team-b)" }} />
      <span className="display text-[15px] font-semibold uppercase tracking-wide text-gray-200">{name}</span>
      <span className={`h-1.5 w-1.5 rounded-full ${possession === t ? "bg-volt" : "bg-transparent"}`} title={possession === t ? "Tiene el disco" : undefined} />
    </span>
  );
  return (
    <div className="hidden items-center rounded-md border border-line bg-bg py-1 lg:flex">
      {side("A", teamA)}
      <span className="display rounded bg-raise px-2.5 text-[20px] font-bold leading-7 text-gray-50">{goals.A}<span className="mx-1.5 text-muted">–</span>{goals.B}</span>
      {side("B", teamB)}
    </div>
  );
}

function Transport({ pb, duration }: { pb: ReturnType<typeof usePlayback>; duration: number }) {
  const btn = "num grid h-7 min-w-7 place-items-center rounded-md border border-line px-2 text-[11px] text-gray-300 hover:bg-line";
  return (
    <div className="flex h-12 shrink-0 items-center gap-2 border-t border-line px-3">
      <button type="button" className={btn} onClick={() => pb.seek(pb.time - 5)} aria-label="Retroceder 5 segundos">−5s</button>
      <button type="button" className="grid h-8 w-10 place-items-center rounded-md bg-volt text-[13px] font-bold text-bg hover:brightness-110" onClick={pb.toggle} aria-label={pb.playing ? "Pausa" : "Reproducir"}>
        {pb.playing ? "❚❚" : "▶"}
      </button>
      <button type="button" className={btn} onClick={() => pb.seek(pb.time + 5)} aria-label="Avanzar 5 segundos">+5s</button>
      <span className="num ml-2 text-[12px] text-gray-100">{fmtClock(pb.time)}</span>
      <span className="num text-[12px] text-muted">/ {fmtClock(duration)}</span>
      <div className="ml-auto flex overflow-hidden rounded border border-line">
        {RATES.map((r) => (
          <button key={r} type="button" onClick={() => pb.setRate(r)}
            className={`num px-2 py-1 text-[11px] ${pb.rate === r ? "bg-raise text-volt" : "text-muted hover:text-gray-300"}`}>
            {r}×
          </button>
        ))}
      </div>
      <span className="hidden text-[10px] text-muted 2xl:inline">espacio · ← → 5 s · shift+← → 1 frame</span>
    </div>
  );
}
