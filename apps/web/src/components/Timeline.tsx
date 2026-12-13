import { memo, useMemo, useRef, type CSSProperties, type ReactNode } from "react";
import { EVENT_LABEL, isCall, isHuck, possessions } from "../analysis";
import { fmtClock, TEAM_RGB } from "../geometry";
import type { GameEvent, MatchData } from "../types";

interface Props {
  data: MatchData;
  time: number;
  selectedId: number | null;
  onSeek: (t: number) => void;
  onSelect: (e: GameEvent) => void;
}

/** Barra de reproducción del partido: quién tuvo el disco en cada momento y las jugadas clave. Clic o arrastre para moverse. */
export function Timeline({ data, time, selectedId, onSeek, onSelect }: Props) {
  const track = useRef<HTMLDivElement>(null);
  const dur = Math.max(data.durationSec, 1);

  const seekFromPointer = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    onSeek(((clientX - r.left) / r.width) * dur);
  };

  return (
    <div className="relative select-none">
      <div ref={track} role="slider" tabIndex={0} aria-label="Momento del partido" aria-valuemin={0} aria-valuemax={Math.round(dur)}
        aria-valuenow={Math.round(time)} aria-valuetext={fmtClock(time)}
        className="absolute inset-0 cursor-pointer touch-none"
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); seekFromPointer(e.clientX); }}
        onPointerMove={(e) => { if (e.buttons === 1) seekFromPointer(e.clientX); }} />
      <Marks data={data} dur={dur} selectedId={selectedId} onSelect={onSelect} />
      <div className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-neon shadow-[0_0_12px_var(--color-neon)]" style={{ left: `${(time / dur) * 100}%` }}>
        <div className="absolute -top-1.5 left-1/2 h-3 w-5 -translate-x-1/2 -rotate-12 rounded-[50%] bg-neon" />
      </div>
    </div>
  );
}

/** Aparte y memorizado: solo el cursor cambia 60 veces por segundo. */
const Marks = memo(function Marks({ data, dur, selectedId, onSelect }: { data: MatchData; dur: number; selectedId: number | null; onSelect: (e: GameEvent) => void }) {
  const pct = (frame: number) => `${((frame / data.fps) / dur) * 100}%`;
  const poss = useMemo(() => possessions(data.events), [data.events]);
  const step = [5, 15, 60, 300].find((s) => dur / s <= 15) ?? 600; // unas 15 marcas como mucho, para que no se pisen

  return (
    <div className="pointer-events-none relative">
      <div className="relative h-8 overflow-hidden rounded-md bg-raise">
        {poss.map((p, i) => (
          <div key={i} className="@container absolute inset-y-0 border-l-2 text-[12px] leading-8"
            style={{ left: pct(p.startFrame), width: pct(p.endFrame - p.startFrame),
              background: `rgba(${TEAM_RGB[p.team]},0.3)`, borderColor: `rgb(${TEAM_RGB[p.team]})` }}>
            <span className="hidden truncate px-1.5 @min-[90px]:block">{p.team === "A" ? data.teamA : data.teamB}, {p.passes} {p.passes === 1 ? "pase" : "pases"}</span>
          </div>
        ))}
      </div>
      <div className="relative h-7">
        {data.events.filter((e) => e.event_type !== "pass" || isHuck(e)).map((e) => {
          const label = e.event_type === "pass" ? "Huck" : EVENT_LABEL[e.event_type];
          return (
            <button key={e.id} type="button" onClick={() => onSelect(e)} title={label} aria-label={`${label} en ${fmtClock(e.start_frame / data.fps)}`}
              className={`pointer-events-auto absolute top-0.5 grid h-6 w-6 -translate-x-1/2 place-items-center rounded-full ${selectedId === e.id ? "bg-line" : "hover:bg-line"}`}
              style={{ left: pct(e.event_type === "turnover" || e.event_type === "goal" ? e.end_frame : e.start_frame) }}>
              <EventIcon e={e} />
            </button>
          );
        })}
      </div>
      <div className="relative h-4 text-[11px] text-muted">
        {Array.from({ length: Math.floor(dur / step) + 1 }, (_, i) => i * step).filter((t) => t / dur < 0.98).map((t) => (
          <span key={t} className={`absolute max-md:even:hidden ${t ? "-translate-x-1/2" : ""}`} style={{ left: `${(t / dur) * 100}%` }}>{fmtClock(t)}</span>
        ))}
      </div>
    </div>
  );
});

/** Cada tipo de jugada tiene su forma, para no depender solo del color. */
export function EventIcon({ e }: { e: GameEvent }) {
  if (e.event_type === "goal") return <Icon kind="goal" style={{ color: e.team ? `rgb(${TEAM_RGB[e.team]})` : undefined }} />;
  if (e.event_type === "turnover") return <Icon kind="turnover" />;
  if (isCall(e)) return <Icon kind="call" />;
  return <Icon kind={isHuck(e) || e.event_type === "pull" ? "huck" : "pass"} />;
}

const SHAPES: Record<"goal" | "turnover" | "huck" | "pass" | "call", ReactNode> = {
  goal: <path d="M4 2v12M4 2.5h9l-2.5 3L13 8.5H4" fill="currentColor" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />,
  turnover: <path d="m3.5 3.5 9 9m0-9-9 9" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />,
  call: <path d="M8 3v6M8 12.6v.1" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />,
  huck: <ellipse cx="8" cy="8" rx="6.5" ry="3.4" transform="rotate(-18 8 8)" fill="var(--color-neon)" />,
  pass: <ellipse cx="8" cy="8" rx="5" ry="2.6" transform="rotate(-18 8 8)" fill="none" stroke="var(--color-muted)" strokeWidth="1.6" />,
};

export const Icon = ({ kind, style }: { kind: keyof typeof SHAPES; style?: CSSProperties }) => (
  <svg width="16" height="16" viewBox="0 0 16 16" className="shrink-0" style={style} aria-hidden>{SHAPES[kind]}</svg>
);
