import { useState } from "react";
import { EVENT_LABEL, isAlert, THROW_LABEL } from "../analysis";
import { requestAdvice } from "../api";
import { fmtClock } from "../geometry";
import type { GameEvent, MatchData } from "../types";

interface Props {
  data: MatchData;
  epv: { value: number | null; team: "A" | "B" | null };
  event: GameEvent | undefined;
  onAdvice: (eventId: number, text: string) => void;
  onSelect: (e: GameEvent) => void;
}

/** Zona 4: asesor táctico. El LLM (Groq) solo se llama al pulsar el botón; las respuestas quedan cacheadas. */
export function AdvisorPanel({ data, epv, event, onAdvice, onSelect }: Props) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const teamName = (t: "A" | "B" | null) => (t === "A" ? data.teamA : t === "B" ? data.teamB : "—");
  const advice = event ? data.advice[event.id] : undefined;
  const alerts = data.events.filter((e) => isAlert(e, data));

  const analyze = async () => {
    if (!event || data.id === "demo") return;
    setLoading(true); setError(null);
    try { onAdvice(event.id, (await requestAdvice(event.id)).advice); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setLoading(false); }
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto">
      <section className="border-b border-line p-4">
        <div className="flex items-center justify-between">
          <span className="label">Probabilidad de gol · EPV</span>
          <span className="num text-[11px]" style={{ color: epv.team === "B" ? "var(--color-team-b)" : "var(--color-team-a)" }}>
            {teamName(epv.team)}
          </span>
        </div>
        <EpvGauge value={epv.value} />
        {event && event.epv_before != null && event.epv_after != null && (
          <div className="mt-1 flex justify-center gap-4 num text-[11px] text-muted">
            <span>antes {event.epv_before.toFixed(2)}</span>
            <span>después {event.epv_after.toFixed(2)}</span>
            <Delta v={event.epv_after - event.epv_before} />
          </div>
        )}
      </section>

      <section className="border-b border-line p-4">
        <div className="label mb-2">Lanzamiento detectado</div>
        {event ? (
          <>
            <div className="flex items-baseline justify-between">
              <span className="display text-[26px] font-bold uppercase leading-none tracking-wide text-gray-50">{event.throw_type ? THROW_LABEL[event.throw_type] ?? event.throw_type : "Sin clasificar"}</span>
              <span className={`label ${event.event_type === "turnover" ? "!text-danger" : ""}`}>{EVENT_LABEL[event.event_type]}</span>
            </div>
            <dl className="mt-3 grid grid-cols-3 gap-2 num">
              <Stat k="Distancia" v={event.distance_meters != null ? `${event.distance_meters.toFixed(1)} m` : "—"} />
              <Stat k="Vuelo" v={event.flight_time_sec != null ? `${event.flight_time_sec.toFixed(2)} s` : "—"} />
              <Stat k="Jugada" v={`#${event.thrower_track_id ?? "?"}→${event.receiver_track_id != null ? `#${event.receiver_track_id}` : "✕"}`} />
            </dl>
          </>
        ) : <p className="text-sm text-muted">Aún no hay lanzamientos en este punto del partido.</p>}
      </section>

      <section className="border-b border-line p-4">
        <div className="mb-2 flex items-center justify-between">
          <span className="label">Recomendación del asesor</span>
          <span className="num rounded border border-alert/30 px-1.5 py-0.5 text-[9px] text-alert">GROQ · GPT-OSS-120B</span>
        </div>
        {advice ? (
          <p className="border-l-2 border-alert pl-3 text-[13px] leading-relaxed text-gray-200">{advice}</p>
        ) : (
          <>
            <button type="button" onClick={analyze} disabled={!event || loading || data.id === "demo"}
              className="w-full rounded-md border border-alert/60 bg-alert/10 px-3 py-2 text-sm font-medium text-alert transition hover:bg-alert/20 disabled:cursor-not-allowed disabled:opacity-40">
              {loading ? "Analizando…" : "Analizar esta jugada"}
            </button>
            <p className="mt-2 text-[11px] text-muted">
              {data.id === "demo"
                ? "En el modo demo solo hay análisis precargados (selecciona una alerta ◆). Con un partido real, la consulta se cachea en PostgreSQL."
                : "Una consulta por jugada; la respuesta queda guardada y no vuelve a gastar tokens."}
            </p>
            {error && <p className="mt-2 text-[12px] text-danger">{error}</p>}
          </>
        )}
      </section>

      <section className="p-4">
        <div className="label mb-2">Alertas ({alerts.length})</div>
        <ul className="space-y-1">
          {alerts.map((e) => (
            <li key={e.id}>
              <button type="button" onClick={() => onSelect(e)}
                className={`flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-[12px] hover:bg-line/60 ${event?.id === e.id ? "bg-line" : ""}`}>
                <span className={`h-2 w-2 rotate-45 ${e.id in data.advice ? "bg-alert" : "border border-alert"}`} />
                <span className="num text-muted">{fmtClock(e.start_frame / data.fps).slice(0, 8)}</span>
                <span className="truncate text-gray-300">{EVENT_LABEL[e.event_type]} · {e.throw_type ? THROW_LABEL[e.throw_type] : "—"}</span>
              </button>
            </li>
          ))}
          {!alerts.length && <li className="text-[12px] text-muted">Sin alertas todavía.</li>}
        </ul>
      </section>
    </div>
  );
}

/** Medidor segmentado de 24 marcas: se lee de un vistazo como un tacómetro. */
function EpvGauge({ value }: { value: number | null }) {
  const v = value == null ? 0 : Math.max(0, Math.min(1, value));
  const N = 24, lit = Math.round(v * N);
  const color = (i: number) => (i / N < 0.3 ? "#f43f5e" : i / N < 0.6 ? "#facc15" : "#d4ff3a");
  return (
    <div className="relative mx-auto mt-3 w-[210px]">
      <svg viewBox="0 0 210 112" className="w-full" aria-label={`EPV ${value == null ? "sin dato" : (v * 100).toFixed(0) + "%"}`}>
        {Array.from({ length: N }, (_, i) => {
          const ang = Math.PI * (1 - (i + 0.5) / N);
          const [c, sn] = [Math.cos(ang), Math.sin(ang)];
          return (
            <line key={i} x1={105 + c * 78} y1={102 - sn * 78} x2={105 + c * 96} y2={102 - sn * 96}
              stroke={i < lit ? color(i) : "#1f2937"} strokeWidth="5" strokeLinecap="round"
              style={{ transition: "stroke 150ms" }} />
          );
        })}
      </svg>
      <div className="absolute inset-x-0 bottom-1 text-center">
        <span className="display text-[46px] font-bold leading-none text-gray-50">{value == null ? "—" : (v * 100).toFixed(0)}</span>
        {value != null && <span className="display ml-0.5 text-xl font-semibold text-muted">%</span>}
      </div>
    </div>
  );
}

const Stat = ({ k, v }: { k: string; v: string }) => (
  <div className="rounded-md border border-line bg-bg px-2 py-1.5">
    <dt className="text-[9px] uppercase tracking-wider text-muted">{k}</dt>
    <dd className="text-[13px] text-gray-100 num">{v}</dd>
  </div>
);

const Delta = ({ v }: { v: number }) => (
  <span className={v >= 0 ? "text-emerald-400" : "text-danger"}>{v >= 0 ? "▲" : "▼"} {Math.abs(v).toFixed(2)}</span>
);
