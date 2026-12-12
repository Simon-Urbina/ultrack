import { useCallback, useEffect, useMemo, useState } from "react";
import { epvAt, eventAt, isHuck, isPass } from "./analysis";
import { health, listMatches, loadMatch } from "./api";
import { PlayList } from "./components/PlayList";
import { TacticalBoard } from "./components/TacticalBoard";
import { Icon, Timeline } from "./components/Timeline";
import { VideoStage } from "./components/VideoStage";
import { Wordmark } from "./components/Logo";
import { buildDemo } from "./demo";
import { fmtClock, fmtNum, HUCK_MIN_M } from "./geometry";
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

  const [tab, setTab] = useState<"plays" | "stats">("plays");

  useEffect(() => {
    health().then(() => { setApiOnline(true); return listMatches(); }).then((all) => {
      setMatches(all);
      const latest = all.find((m) => m.status === "done"); // vienen del más reciente al más antiguo
      if (latest) setSource(latest.id);
    }).catch(() => setApiOnline(false));
  }, []);

  useEffect(() => {
    setLoadError(null);
    if (source === "demo") { setMatch(demo); return; }
    loadMatch(source).then(setMatch).catch((e) => { setLoadError(String(e.message ?? e)); setSource("demo"); });
  }, [source, demo]);

  const pb = usePlayback(match.durationSec, match.videoUrl ? video : null);
  const data = useFrames(match, pb.time, setLoadError);
  const frameIdx = useMemo(() => frameIndexAt(data, pb.time), [data, pb.time]);
  const frame = data.frames[frameIdx];
  const curFrame = frame?.frame_idx ?? Math.round(pb.time * data.fps);
  const event = eventAt(data.events, curFrame);
  const possession = epvAt(data.events, curFrame).team;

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

  const select = useCallback((e: GameEvent) => seek((e.start_frame + 0.5) / match.fps), [seek, match.fps]);
  const saveAdvice = useCallback((id: number, text: string) => setMatch((d) => ({ ...d, advice: { ...d.advice, [id]: text } })), []);
  const step = (dir: 1 | -1) => {
    // Medio segundo de margen: «anterior» justo al empezar una jugada va a la de antes, no a la misma.
    const next = dir > 0 ? data.events.find((e) => e.start_frame > curFrame)
      : data.events.filter((e) => e.start_frame < curFrame - data.fps / 2).at(-1);
    if (next) select(next);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLSelectElement || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.code === "Space" && !(e.target instanceof HTMLButtonElement)) { e.preventDefault(); pb.toggle(); }
      if (e.code === "ArrowLeft") pb.seek(pb.time - (e.shiftKey ? 1 / data.fps : 5));
      if (e.code === "ArrowRight") pb.seek(pb.time + (e.shiftKey ? 1 / data.fps : 5));
      if (e.code === "KeyN") step(1);
      if (e.code === "KeyP") step(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="flex min-h-full flex-col xl:h-full">
      <header className="flex flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
        <Wordmark />
        <ScoreBug data={data} goals={goals} possession={possession} />
        <label className="flex min-w-0 items-center gap-2 text-[14px] text-muted xl:ml-auto">
          Partido
          <select value={String(source)} onChange={(e) => setSource(e.target.value === "demo" ? "demo" : Number(e.target.value))}
            className="min-w-0 max-w-[380px] flex-1 rounded-md border border-line bg-panel px-3 py-2 text-text hover:border-muted">
            {matches.map((m) => (
              <option key={m.id} value={m.id} disabled={m.status !== "done"}>{m.title}{STATUS[m.status] ?? ""}</option>
            ))}
            <option value="demo">{demo.title}</option>
          </select>
        </label>
        <Shortcuts />
      </header>
      {(loadError || apiOnline === false) && (
        <p role="alert" className="mx-4 mb-3 rounded-md bg-raise px-4 py-2 text-[14px]">
          {loadError ? `No se pudo cargar el partido: ${loadError}`
            : "Estás viendo un partido de ejemplo. Para abrir los tuyos, inicia la API y recarga la página."}
        </p>
      )}

      <main className="grid min-h-0 flex-1 gap-3 px-4 pb-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(400px,1fr)] xl:grid-rows-[minmax(0,1fr)_auto]">
        <section aria-label="Video" className="aspect-video min-h-0 overflow-hidden rounded-xl xl:aspect-auto">
          <VideoStage data={data} frameIdx={frameIdx} onVideo={setVideo} />
        </section>

        <section aria-label="Reproducción" className="min-w-0 rounded-xl bg-panel px-4 pb-2 pt-3 xl:col-span-2 xl:row-start-2">
          <Transport pb={pb} duration={data.durationSec} onStep={step} />
          <Timeline data={data} time={pb.time} selectedId={event?.id ?? null} onSeek={seek} onSelect={select} />
        </section>

        <div className="flex min-h-0 min-w-0 flex-col gap-3 xl:col-start-2 xl:row-start-1">
          <section aria-label="Cancha desde arriba" className="rounded-xl bg-panel px-2 pb-2 pt-3">
            <div className="flex flex-wrap items-baseline gap-x-4 px-2 text-[13px] text-muted">
              <h2 className="mr-auto font-display text-[18px] font-semibold text-text">Cancha desde arriba</h2>
              <Key color="var(--color-team-a)" name={data.teamA} />
              <Key color="var(--color-team-b)" name={data.teamB} />
              <Key color="var(--color-neon)" name="Disco" />
            </div>
            <div className="aspect-[100/45]"><TacticalBoard data={data} frame={frame} /></div>
          </section>

          <section aria-label="Jugadas y estadísticas" className="flex h-[480px] min-h-0 flex-col rounded-xl bg-panel xl:h-auto xl:flex-1">
            <div className="flex gap-5 px-4 pb-3 pt-3">
              {([["plays", "Jugadas"], ["stats", "Estadísticas"]] as const).map(([id, name]) => (
                <button key={id} type="button" aria-pressed={tab === id} onClick={() => setTab(id)}
                  className={`border-b-2 pb-0.5 font-display text-[18px] font-semibold ${tab === id ? "border-neon" : "border-transparent text-muted hover:text-text"}`}>
                  {name}
                </button>
              ))}
            </div>
            <div className="min-h-0 flex-1">
              {tab === "plays" ? <PlayList data={data} current={event} onSelect={select} onAdvice={saveAdvice} />
                : <TeamStats data={data} curFrame={curFrame} />}
            </div>
          </section>
        </div>
      </main>
    </div>
  );
}

const STATUS: Record<string, string> = { pending: " (en espera)", processing: " (procesando)", error: " (falló)" };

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

const Key = ({ color, name }: { color: string; name: string }) => (
  <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: color }} />{name}</span>
);

const mean = (v: number[]) => (v.length ? `${fmtNum(v.reduce((a, b) => a + b) / v.length, 1)} m` : "Sin datos");

/** Comparación de los dos equipos hasta el momento que se está viendo. */
function TeamStats({ data, curFrame }: { data: MatchData; curFrame: number }) {
  const st = { A: { pases: 0, hucks: 0, to: 0, dist: [] as number[], gain: [] as number[] }, B: { pases: 0, hucks: 0, to: 0, dist: [] as number[], gain: [] as number[] } };
  for (const e of data.events) {
    if (!e.team || e.end_frame > curFrame) continue;
    const t = st[e.team];
    if (isPass(e)) { t.pases++; if (e.distance_meters != null) t.dist.push(e.distance_meters); if (isHuck(e)) t.hucks++; if (e.yards_gained_m != null) t.gain.push(e.yards_gained_m); }
    if (e.event_type === "turnover") t.to++;
  }
  const rows: [string, (t: typeof st.A) => string][] = [
    ["Pases completados", (t) => String(t.pases)],
    [`Hucks (${HUCK_MIN_M} m o más)`, (t) => String(t.hucks)],
    ["Turnovers", (t) => String(t.to)],
    ["Distancia media por pase", (t) => mean(t.dist)],
    ["Avance medio por pase", (t) => mean(t.gain)],
  ];
  return (
    <table className="mx-4 w-[calc(100%-2rem)] text-[14px]">
      <thead>
        <tr>
          <th className="pb-2 text-left font-normal text-muted">Hasta {fmtClock(curFrame / data.fps)}</th>
          <th className="pb-2 text-right font-medium text-team-a">{data.teamA}</th>
          <th className="pb-2 pl-4 text-right font-medium text-team-b">{data.teamB}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([k, f]) => (
          <tr key={k} className="border-t border-line">
            <th className="py-2.5 text-left font-normal">{k}</th>
            <td className="text-right font-display text-[20px] font-semibold">{f(st.A)}</td>
            <td className="pl-4 text-right font-display text-[20px] font-semibold">{f(st.B)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Marcador; el disco rosado está junto al equipo que lo tiene. */
function ScoreBug({ data, goals, possession }: { data: MatchData; goals: { A: number; B: number }; possession: "A" | "B" | null }) {
  const side = (t: "A" | "B", name: string) => (
    <span className={`flex items-center gap-2 ${t === "B" ? "flex-row-reverse" : ""}`}>
      <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: `var(--color-team-${t.toLowerCase()})` }} />
      <span className="text-[19px] font-semibold leading-tight">{name}</span>
      <span className={possession === t ? "" : "invisible"} title="Tiene el disco" role="img" aria-label="Tiene el disco"><Icon kind="huck" /></span>
    </span>
  );
  return (
    <div className="flex items-center gap-3 font-display">
      {side("A", data.teamA)}
      <span className="whitespace-nowrap text-[26px] font-bold leading-none">{goals.A} - {goals.B}</span>
      {side("B", data.teamB)}
    </div>
  );
}

function Shortcuts() {
  const keys = [
    ["Espacio", "Reproducir o pausar"], ["N / P", "Jugada siguiente o anterior"],
    ["← / →", "Mover 5 segundos"], ["Mayús + ← / →", "Mover un cuadro"],
  ];
  return (
    <details className="relative hidden text-[14px] md:block">
      <summary className="list-none rounded-md px-3 py-2 text-muted hover:bg-raise hover:text-text">Atajos de teclado</summary>
      <dl className="absolute right-0 z-20 mt-1 grid w-[340px] grid-cols-[auto_1fr] gap-x-4 gap-y-2 rounded-lg border border-line bg-raise p-4">
        {keys.map(([k, v]) => <div key={k} className="contents"><dt className="font-medium">{k}</dt><dd className="text-muted">{v}</dd></div>)}
      </dl>
    </details>
  );
}

function Transport({ pb, duration, onStep }: { pb: ReturnType<typeof usePlayback>; duration: number; onStep: (dir: 1 | -1) => void }) {
  const btn = "rounded-md px-3 py-2 text-[14px] first-letter:uppercase hover:bg-raise";
  return (
    <div className="mb-3 flex flex-wrap items-center gap-x-2 gap-y-1">
      <button type="button" onClick={pb.toggle}
        className="w-[112px] neon rounded-md py-2 text-[14px]">
        {pb.playing ? "Pausar" : "Reproducir"}
      </button>
      <button type="button" className={btn} aria-label="Jugada anterior" onClick={() => onStep(-1)}><span className="max-sm:hidden">Jugada </span>anterior</button>
      <button type="button" className={btn} aria-label="Jugada siguiente" onClick={() => onStep(1)}><span className="max-sm:hidden">Jugada </span>siguiente</button>
      <span className="px-2 text-[14px]">{fmtClock(pb.time)} <span className="text-muted">de {fmtClock(duration)}</span></span>
      <span className="flex items-center gap-4 text-[13px] text-muted sm:ml-auto">
        <span className="hidden items-center gap-1.5 md:flex"><Icon kind="goal" /> Gol</span>
        <span className="hidden items-center gap-1.5 md:flex"><Icon kind="huck" /> Huck o pull</span>
        <span className="hidden items-center gap-1.5 md:flex"><Icon kind="turnover" /> Turnover</span>
        <span className="hidden items-center gap-1.5 md:flex"><Icon kind="call" /> Llamada</span>
        <label className="flex items-center gap-2">
          Velocidad
          <select value={pb.rate} onChange={(e) => pb.setRate(Number(e.target.value))}
            className="rounded-md border border-line bg-panel px-2 py-1.5 text-text hover:border-muted">
            {RATES.map((r) => <option key={r} value={r}>{String(r).replace(".", ",")}x</option>)}
          </select>
        </label>
      </span>
    </div>
  );
}
