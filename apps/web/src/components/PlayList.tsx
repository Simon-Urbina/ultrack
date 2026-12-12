import { memo, useEffect, useRef, useState } from "react";
import { EVENT_LABEL, isAlert, isCall, isHuck, THROW_LABEL } from "../analysis";
import { requestAdvice } from "../api";
import { fmtClock, fmtNum } from "../geometry";
import type { GameEvent, MatchData } from "../types";
import { EventIcon } from "./Timeline";

const FILTERS: { name: string; test: (e: GameEvent, data: MatchData) => boolean }[] = [
  { name: "Todas", test: () => true },
  { name: "Goles", test: (e) => e.event_type === "goal" },
  { name: "Hucks", test: isHuck },
  { name: "Turnovers", test: (e) => e.event_type === "turnover" },
  { name: "Llamadas", test: isCall },
  { name: "Para revisar", test: isAlert },
];

interface Props {
  data: MatchData;
  current: GameEvent | undefined;
  onSelect: (e: GameEvent) => void;
  onAdvice: (eventId: number, text: string) => void;
}

/** Todas las jugadas en orden. La que se está viendo se abre sola con su detalle y el análisis. */
export const PlayList = memo(function PlayList({ data, current, onSelect, onAdvice }: Props) {
  const [filter, setFilter] = useState(FILTERS[0]);
  const list = useRef<HTMLUListElement>(null);
  const shown = data.events.filter((e) => filter.test(e, data));

  // Solo se mueve la lista, no la página entera (en el celular van una debajo de la otra).
  useEffect(() => {
    const ul = list.current, li = ul?.querySelector<HTMLElement>("[data-current]");
    if (!ul || !li) return;
    const top = li.offsetTop - ul.offsetTop;
    if (top < ul.scrollTop || top + li.offsetHeight > ul.scrollTop + ul.clientHeight) ul.scrollTo({ top: top - 8 });
  }, [current?.id, filter]);

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap gap-1.5 px-4 pb-3" role="group" aria-label="Filtrar jugadas">
        {FILTERS.map((f) => (
          <button key={f.name} type="button" aria-pressed={f === filter} onClick={() => setFilter(f)}
            className={`rounded-full px-3 py-1 text-[13px] ${f === filter ? "bg-text font-medium text-bg" : "bg-raise text-muted hover:text-text"}`}>
            {f.name} {data.events.filter((e) => f.test(e, data)).length}
          </button>
        ))}
      </div>
      <ul ref={list} className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
        {shown.map((e) => {
          const open = e.id === current?.id;
          return (
            <li key={e.id} data-current={open || undefined} className={open ? "rounded-lg bg-raise" : ""}>
              <button type="button" onClick={() => onSelect(e)} aria-current={open || undefined}
                className={`flex w-full items-center gap-3 rounded-lg px-2 py-2 text-left text-[14px] ${open ? "" : "hover:bg-raise/60"}`}>
                <span className="w-10 shrink-0 text-right text-[13px] text-muted">{fmtClock(e.start_frame / data.fps)}</span>
                <EventIcon e={e} />
                <span className="min-w-0 flex-1 truncate">{describe(e)}</span>
                <span className="shrink-0 text-[13px]" style={{ color: `var(--color-team-${e.team === "B" ? "b" : "a"})` }}>
                  {e.team && (e.team === "B" ? data.teamB : data.teamA)}
                </span>
              </button>
              {open && <Detail e={e} data={data} onAdvice={onAdvice} />}
            </li>
          );
        })}
        {!shown.length && (
          <li className="px-2 py-4 text-[14px] text-muted">
            {data.events.length ? "No hay jugadas de este tipo. Elige «Todas» para ver el resto." : "No se detectaron jugadas en este partido."}
          </li>
        )}
      </ul>
    </div>
  );
});

function describe(e: GameEvent): string {
  if (e.event_type === "goal") return e.receiver_track_id == null ? "Gol" : `Gol de #${e.receiver_track_id}`;
  if (isCall(e)) return EVENT_LABEL[e.event_type];
  if (e.event_type === "turnover") return `Turnover de #${e.thrower_track_id ?? "?"}`;
  return `${isHuck(e) ? "Huck" : EVENT_LABEL[e.event_type]} de #${e.thrower_track_id ?? "?"} a #${e.receiver_track_id ?? "?"}`;
}

function Detail({ e, data, onAdvice }: { e: GameEvent; data: MatchData; onAdvice: Props["onAdvice"] }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const advice = data.advice[e.id];
  const facts = [
    e.distance_meters != null && `${fmtNum(e.distance_meters, 1)} m`,
    e.event_type !== "turnover" && e.yards_gained_m != null && `${e.yards_gained_m < 0 ? "retrocede" : "avanza"} ${fmtNum(Math.abs(e.yards_gained_m), 1)} m`,
    e.flight_time_sec != null && `${fmtNum(e.flight_time_sec, 1)} s en el aire`,
    e.throw_type && (THROW_LABEL[e.throw_type] ?? e.throw_type),
  ].filter(Boolean);

  const analyze = async () => {
    setLoading(true); setError(null);
    try { onAdvice(e.id, (await requestAdvice(e.id)).advice); }
    catch (err) { setError(err instanceof Error ? err.message : String(err)); }
    finally { setLoading(false); }
  };

  return (
    <div className="space-y-3 px-3 pb-3 text-[14px]">
      {facts.length > 0 && <p className="text-muted">{facts.join(", ")}</p>}
      {e.epv_before != null && e.epv_after != null && <GoalChance before={e.epv_before} after={e.epv_after} />}
      {e.origin_x == null && <p className="text-muted">{isCall(e) ? "Lo anunció la transmisión." : "Lo dice el marcador de la transmisión: no se vio el pase."}</p>}
      {advice ? <p className="max-w-[65ch] leading-relaxed">{advice}</p>
        : data.id !== "demo" && e.origin_x != null && (
          <button type="button" onClick={analyze} disabled={loading}
            className="neon rounded-md px-4 py-2 disabled:opacity-60">
            {loading ? "Analizando…" : "Analizar esta jugada"}
          </button>
        )}
      {error && <p role="alert">No se pudo analizar: {error}</p>}
    </div>
  );
}

/** Cuánto cambió la probabilidad de gol con la jugada: barra llena hasta «después» y una marca en «antes». */
function GoalChance({ before, after }: { before: number; after: number }) {
  return (
    <div>
      <p>Probabilidad de gol: {fmtNum(before * 100)} % antes, <strong>{fmtNum(after * 100)} % después</strong></p>
      <div className="relative mt-1.5 h-2 rounded-full bg-line">
        <div className="h-full rounded-full bg-text" style={{ width: `${after * 100}%` }} />
        <div className="absolute -inset-y-1 w-0.5 bg-muted" style={{ left: `${before * 100}%` }} />
      </div>
    </div>
  );
}
