import { useMemo, useRef, type ReactNode } from "react";
import { isAlert, isHuck, possessions } from "../analysis";
import { fmtClock } from "../geometry";
import type { GameEvent, MatchData } from "../types";

interface Props {
  data: MatchData;
  time: number;
  selectedId: number | null;
  onSeek: (t: number) => void;
  onSelect: (e: GameEvent) => void;
}

/** Zona 3: timeline multi-carril (Posesiones, Hucks, Turnovers, Alertas IA). Clic o arrastre para navegar. */
export function Timeline({ data, time, selectedId, onSeek, onSelect }: Props) {
  const track = useRef<HTMLDivElement>(null);
  const dur = Math.max(data.durationSec, 1);
  const pct = (frame: number) => `${((frame / data.fps) / dur) * 100}%`;
  const poss = useMemo(() => possessions(data.events), [data.events]);
  const hucks = useMemo(() => data.events.filter(isHuck), [data.events]);
  const turns = useMemo(() => data.events.filter((e) => e.event_type === "turnover"), [data.events]);
  const alerts = useMemo(() => data.events.filter((e) => isAlert(e, data)), [data]);
  const step = [5, 15, 60, 300].find((s) => dur / s <= 15) ?? 600; // unas 15 marcas como mucho, para que no se pisen

  const seekFromPointer = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    onSeek(((clientX - r.left) / r.width) * dur);
  };

  const lanes: { name: string; key: string; count: number; body: ReactNode }[] = [
    {
      name: "Posesiones", key: "linear-gradient(90deg,var(--color-team-a) 50%,var(--color-team-b) 50%)", count: poss.length,
      body: poss.map((p, i) => (
        <div key={i} className="absolute top-1.5 bottom-1.5 rounded-sm border-l-2 px-1.5 text-[10px] leading-[22px] num truncate"
          style={{ left: pct(p.startFrame), width: `calc(${pct(p.endFrame - p.startFrame)} - 2px)`,
            background: p.team === "A" ? "rgba(94,234,212,0.13)" : "rgba(251,113,133,0.13)",
            borderColor: p.team === "A" ? "var(--color-team-a)" : "var(--color-team-b)" }}
          title={`${p.team === "A" ? data.teamA : data.teamB}: ${p.passes} pases, ${p.outcome === "goal" ? "gol" : p.outcome === "turnover" ? "turnover" : "en curso"}`}>
          {p.passes}P {p.outcome === "goal" ? "· GOL" : p.outcome === "turnover" ? "· TO" : ""}
        </div>
      )),
    },
    {
      name: "Hucks >25 m", key: "var(--color-volt)", count: hucks.length,
      body: hucks.map((e) => (
        <Item key={e.id} e={e} sel={selectedId === e.id} onSelect={onSelect} left={pct(e.start_frame)}
          width={pct(Math.max(e.end_frame - e.start_frame, data.fps * 0.4))} className="bg-volt text-bg font-semibold">
          {e.distance_meters?.toFixed(0)} m
        </Item>
      )),
    },
    {
      name: "Turnovers", key: "var(--color-danger)", count: turns.length,
      body: turns.map((e) => (
        <Marker key={e.id} e={e} sel={selectedId === e.id} onSelect={onSelect} left={pct(e.end_frame)} className="bg-danger" />
      )),
    },
    {
      name: "Alertas IA", key: "var(--color-alert)", count: alerts.length,
      body: alerts.map((e) => (
        <Marker key={e.id} e={e} sel={selectedId === e.id} onSelect={onSelect} left={pct(e.start_frame)}
          className={e.id in data.advice ? "bg-alert rotate-45 rounded-none" : "border-2 border-alert rotate-45 rounded-none"} />
      )),
    },
  ];

  return (
    <div className="flex h-full flex-col select-none">
      <div className="grid grid-cols-[132px_1fr] border-b border-line">
        <div className="label px-3 py-1.5">Línea de tiempo</div>
        <div className="relative h-6">
          {Array.from({ length: Math.floor(dur / step) + 1 }, (_, i) => (
            <span key={i} className={`absolute top-1 num text-[10px] text-muted ${i ? "-translate-x-1/2" : "pl-1"}`} style={{ left: `${((i * step) / dur) * 100}%` }}>
              {fmtClock(i * step).slice(0, 5)}
            </span>
          ))}
        </div>
      </div>
      <div className="relative flex-1">
        {lanes.map((l) => (
          <div key={l.name} className="grid grid-cols-[132px_1fr] border-b border-line/70 last:border-b-0">
            <div className="flex items-center justify-between px-3">
              <span className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-sm" style={{ background: l.key }} />
                <span className="display text-[13px] font-semibold uppercase tracking-wide text-gray-300">{l.name}</span>
              </span>
              <span className="num text-[11px] text-muted">{l.count}</span>
            </div>
            <div className="relative h-[34px] bg-[repeating-linear-gradient(90deg,transparent_0,transparent_calc(10%-1px),rgba(31,41,55,0.6)_calc(10%-1px),rgba(31,41,55,0.6)_10%)]">{l.body}</div>
          </div>
        ))}
        {/* Capa de navegación + playhead sobre los carriles */}
        <div className="absolute inset-y-0 left-[132px] right-0">
          <div ref={track} className="absolute inset-0 cursor-col-resize"
            onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); seekFromPointer(e.clientX); }}
            onPointerMove={(e) => { if (e.buttons === 1) seekFromPointer(e.clientX); }} />
          <div className="pointer-events-none absolute inset-y-0 w-px bg-volt shadow-[0_0_8px_#d4ff3a]" style={{ left: `${(time / dur) * 100}%` }}>
            <div className="absolute -top-1 -left-[4px] h-2 w-[9px] bg-volt [clip-path:polygon(0_0,100%_0,50%_100%)]" />
          </div>
        </div>
      </div>
    </div>
  );
}

type ItemProps = { e: GameEvent; sel: boolean; onSelect: (e: GameEvent) => void; left: string; className: string };

function Item({ e, sel, onSelect, left, width, className, children }: ItemProps & { width: string; children: ReactNode }) {
  return (
    <button type="button" onClick={() => onSelect(e)} style={{ left, width }}
      className={`absolute z-10 top-1.5 bottom-1.5 rounded-sm px-1 text-[10px] num truncate ${className} ${sel ? "ring-2 ring-volt" : ""}`}>
      {children}
    </button>
  );
}

function Marker({ e, sel, onSelect, left, className }: ItemProps) {
  return (
    <button type="button" onClick={() => onSelect(e)} style={{ left }} aria-label={`Evento ${e.id}`}
      className={`absolute z-10 top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ${className} ${sel ? "ring-2 ring-volt ring-offset-1 ring-offset-bg" : ""}`} />
  );
}
