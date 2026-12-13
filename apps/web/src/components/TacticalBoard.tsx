import { DISC_COLOR, DISC_RGB, DISPLAY, FIELDS, HUCK_MIN_M, INK, TEAM_COLOR, TEAM_RGB } from "../geometry";
import type { GameEvent, MatchData, TrackingFrame } from "../types";
import { useCanvas } from "../useCanvas";

const VECTOR_MEMORY_SEC = 6;
const STRIPE_M = 5; // franjas de corte de pasto, como en un estadio

/** Zona 2: pizarra táctica con jugadores y trayectorias de pase recientes. */
export function TacticalBoard({ data, frame }: { data: MatchData; frame: TrackingFrame | undefined }) {
  const ref = useCanvas((ctx, cw, ch) => {
    const { length: FIELD_L, width: FIELD_W, endzone: ENDZONE } = FIELDS[data.field];
    const pad = 14;
    const k = Math.min((cw - pad * 2) / FIELD_L, (ch - pad * 2 - 16) / FIELD_W);
    const ox = (cw - FIELD_L * k) / 2, oy = (ch - 16 - FIELD_W * k) / 2;
    const X = (m: number) => ox + m * k, Y = (m: number) => oy + m * k;

    // Pasto: franjas alternas
    for (let m = 0, i = 0; m < FIELD_L; m += STRIPE_M, i++) {
      ctx.fillStyle = i % 2 ? "#281A40" : "#241739";
      ctx.fillRect(X(m), Y(0), Math.min(STRIPE_M, FIELD_L - m) * k + 0.5, FIELD_W * k);
    }
    // Endzones con el tinte y el nombre del equipo que defiende cada una: cambian con cada punto
    const side = (data.sides?.filter(([from]) => from <= (frame?.frame_idx ?? 0)).at(-1) ?? data.sides?.[0])?.[1];
    const defends = side && (side === "right" ? ["A", "B"] as const : ["B", "A"] as const); // [izquierda, derecha]
    const tint = (x0: number, rgb: string) => {
      const g = ctx.createLinearGradient(X(x0), 0, X(x0 + ENDZONE), 0);
      g.addColorStop(x0 === 0 ? 0 : 1, `rgba(${rgb},0.28)`); g.addColorStop(x0 === 0 ? 1 : 0, `rgba(${rgb},0.06)`);
      ctx.fillStyle = g; ctx.fillRect(X(x0), Y(0), ENDZONE * k, FIELD_W * k);
    };
    if (defends) { tint(0, TEAM_RGB[defends[0]]); tint(FIELD_L - ENDZONE, TEAM_RGB[defends[1]]); }

    ctx.strokeStyle = "rgba(243,238,251,0.45)"; ctx.lineWidth = 1.25;
    ctx.strokeRect(X(0), Y(0), FIELD_L * k, FIELD_W * k);
    for (const m of [ENDZONE, FIELD_L - ENDZONE]) {
      ctx.beginPath(); ctx.moveTo(X(m), Y(0)); ctx.lineTo(X(m), Y(FIELD_W)); ctx.stroke();
    }
    for (const m of [ENDZONE * 2, FIELD_L - ENDZONE * 2]) { // brick marks
      ctx.beginPath(); ctx.moveTo(X(m) - 3, Y(FIELD_W / 2) - 3); ctx.lineTo(X(m) + 3, Y(FIELD_W / 2) + 3);
      ctx.moveTo(X(m) + 3, Y(FIELD_W / 2) - 3); ctx.lineTo(X(m) - 3, Y(FIELD_W / 2) + 3); ctx.stroke();
    }
    ctx.font = `500 12px ${DISPLAY}`; ctx.fillStyle = "#A99CC4"; ctx.textAlign = "center";
    for (let m = 0; m <= FIELD_L; m += 20) ctx.fillText(m ? `${m} m` : "0", X(m), Y(FIELD_W) + 14);
    ctx.font = `600 15px ${DISPLAY}`; ctx.fillStyle = "rgba(243,238,251,0.6)";
    if (defends) for (const [cx, team] of [[ENDZONE / 2, defends[0]], [FIELD_L - ENDZONE / 2, defends[1]]] as const) {
      ctx.save(); ctx.translate(X(cx), Y(FIELD_W / 2)); ctx.rotate(-Math.PI / 2);
      ctx.fillText(team === "A" ? data.teamA : data.teamB, 0, 4); ctx.restore();
    }
    ctx.textAlign = "start";

    if (!frame) return;
    const cur = frame.frame_idx;
    const mem = VECTOR_MEMORY_SEC * data.fps;
    for (const e of data.events) {
      if (e.origin_x == null || e.dest_x == null) continue;
      const inFlight = e.start_frame <= cur && cur < e.end_frame;
      const age = cur - e.end_frame;
      if (!inFlight && (age < 0 || age > mem)) continue;
      const progress = inFlight ? (cur - e.start_frame) / Math.max(1, e.end_frame - e.start_frame) : 1;
      drawFlight(ctx, e, X, Y, inFlight ? 1 : 0.85 * (1 - age / mem), progress);
    }

    for (const p of [...frame.players].sort((a, b) => Number(!!a.has_disc) - Number(!!b.has_disc))) {
      const color = TEAM_COLOR[p.team] ?? TEAM_COLOR["?"];
      const r = Math.max(7, k * 1.25);
      const [px, py] = [X(p.x), Y(p.y)];
      if (p.has_disc) {
        ctx.strokeStyle = DISC_COLOR; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.arc(px, py, r + 5, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.fillStyle = INK;
      ctx.beginPath(); ctx.arc(px, py, r + 1.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(px, py, r, 0, Math.PI * 2); ctx.fill();
      const label = String(p.id);
      const fs = Math.max(7, (r * 3) / Math.max(2, label.length));
      ctx.fillStyle = INK; ctx.textAlign = "center";
      ctx.font = `700 ${fs}px ${DISPLAY}`;
      ctx.fillText(label, px, py + fs * 0.36);
      ctx.textAlign = "start";
    }
    if (frame.disc_x != null) {
      ctx.fillStyle = DISC_COLOR; ctx.shadowColor = DISC_COLOR; ctx.shadowBlur = 14;
      ctx.beginPath(); ctx.ellipse(X(frame.disc_x), Y(frame.disc_y!), 4.2, 2.6, 0, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
    }
  });

  return <div className="relative h-full"><canvas ref={ref} className="absolute inset-0 h-full w-full" /></div>;
}

/** Trayectoria curva (el disco planea): arco cuadrático, sólido si se completó, trazándose si está en vuelo. */
function drawFlight(ctx: CanvasRenderingContext2D, e: GameEvent, X: (m: number) => number, Y: (m: number) => number, alpha: number, progress: number) {
  const huck = (e.distance_meters ?? 0) >= HUCK_MIN_M;
  const turnover = e.event_type === "turnover";
  const rgb = turnover ? "243,238,251" : DISC_RGB;
  const [x1, y1, x2, y2] = [X(e.origin_x!), Y(e.origin_y!), X(e.dest_x!), Y(e.dest_y!)];
  const len = Math.hypot(x2 - x1, y2 - y1);
  const a = Math.atan2(y2 - y1, x2 - x1);
  const bend = Math.min(40, len * 0.18);
  const [cx, cy] = [(x1 + x2) / 2 + Math.sin(a) * bend, (y1 + y2) / 2 - Math.cos(a) * bend];
  const q = (t: number): [number, number] => [
    (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t * t * x2,
    (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t * t * y2,
  ];

  ctx.lineCap = "round";
  ctx.lineWidth = huck ? 2.5 : 1.6;
  const steps = 32;
  for (let i = 1; i <= Math.ceil(steps * progress); i++) {
    const [ax, ay] = q((i - 1) / steps), [bx, by] = q(Math.min(i / steps, progress));
    ctx.strokeStyle = `rgba(${rgb},${alpha * (0.25 + 0.75 * (i / steps))})`; // estela: tenue al inicio
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  }
  ctx.lineCap = "butt";
  if (progress >= 1) {
    ctx.fillStyle = `rgba(${rgb},${alpha})`;
    if (turnover) {
      ctx.strokeStyle = `rgba(${rgb},${alpha})`; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x2 - 4, y2 - 4); ctx.lineTo(x2 + 4, y2 + 4); ctx.moveTo(x2 + 4, y2 - 4); ctx.lineTo(x2 - 4, y2 + 4); ctx.stroke();
    } else {
      ctx.beginPath(); ctx.arc(x2, y2, 2.5, 0, Math.PI * 2); ctx.fill();
    }
  }
  if (huck || turnover) {
    const label = turnover ? "Turnover" : `${e.event_type === "pull" ? "Pull" : "Huck"} de ${e.distance_meters!.toFixed(0)} m`;
    const [mx, my] = q(progress < 1 ? progress : 0.5); // en vuelo la etiqueta acompaña la punta
    ctx.font = `700 14px ${DISPLAY}`;
    const w = ctx.measureText(label).width + 10;
    const lx = mx + Math.sin(a) * 12, ly = my - Math.cos(a) * 12;
    ctx.fillStyle = `rgba(${rgb},${alpha})`;
    ctx.fillRect(lx - w / 2, ly - 8, w, 16);
    ctx.fillStyle = INK; ctx.textAlign = "center";
    ctx.fillText(label, lx, ly + 4); ctx.textAlign = "start";
  }
}
