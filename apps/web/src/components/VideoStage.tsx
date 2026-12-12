import { useMemo, useState } from "react";
import { applyH, DISC_COLOR, DISC_RGB, DISPLAY, ENDZONE, FIELD_L, FIELD_W, INK, invert3, TEAM_COLOR } from "../geometry";
import type { MatchData } from "../types";
import { useCanvas } from "../useCanvas";

const TRAIL_SEC = 0.8;

interface Props {
  data: MatchData;
  frameIdx: number; // índice en data.frames
  onVideo: (v: HTMLVideoElement | null) => void;
}

/** Zona 1: video con overlay de anillos de tracking y estela del disco (metros -> píxeles con H⁻¹). */
export function VideoStage({ data, frameIdx, onVideo }: Props) {
  const [videoError, setVideoError] = useState(false);
  const [videoSize, setVideoSize] = useState<{ w: number; h: number } | null>(null);
  const h = data.frames[frameIdx]?.homography ?? data.homography; // por frame con cámara móvil
  const toPx = useMemo(() => (h ? invert3(h) : null), [h]);

  const ref = useCanvas((ctx, cw, ch) => {
    const src = data.frameSize ?? videoSize;
    if (!toPx || !src) return;
    // object-contain: el video ocupa el máximo posible manteniendo proporción.
    const k = Math.min(cw / src.w, ch / src.h);
    const ox = (cw - src.w * k) / 2, oy = (ch - src.h * k) / 2;
    const P = (x: number, y: number): [number, number] => {
      const [u, v] = applyH(toPx, x, y);
      return [ox + u * k, oy + v * k];
    };

    if (!data.videoUrl) drawSimulatedField(ctx, P);

    const f = data.frames[frameIdx];
    if (!f) return;

    // Estela del disco
    const n = Math.round(TRAIL_SEC * data.fps);
    const pts = data.frames.slice(Math.max(0, frameIdx - n), frameIdx + 1)
      .filter((q) => q.disc_x != null).map((q) => P(q.disc_x!, q.disc_y!));
    for (let i = 1; i < pts.length; i++) {
      ctx.strokeStyle = `rgba(${DISC_RGB},${(i / pts.length) * 0.9})`;
      ctx.lineWidth = 1 + (i / pts.length) * 3;
      ctx.beginPath(); ctx.moveTo(...pts[i - 1]); ctx.lineTo(...pts[i]); ctx.stroke();
    }

    // Anillos en los pies, ordenados de fondo a frente
    for (const p of [...f.players].sort((a, b) => a.y - b.y)) {
      const [cx, cy] = P(p.x, p.y);
      const rx = Math.max(6, Math.abs(P(p.x + 0.8, p.y)[0] - cx));
      const color = TEAM_COLOR[p.team] ?? TEAM_COLOR["?"];
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.beginPath(); ctx.ellipse(cx, cy, rx, rx * 0.38, 0, 0, Math.PI * 2); ctx.stroke();
      if (p.has_disc) {
        ctx.strokeStyle = DISC_COLOR;
        ctx.shadowColor = DISC_COLOR; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.ellipse(cx, cy, rx * 1.45, rx * 0.55, 0, 0, Math.PI * 2); ctx.stroke();
        ctx.shadowBlur = 0;
      }
      // Chip con el número sobre un tallo corto, como los gráficos de transmisión
      const label = String(p.id);
      ctx.font = `700 13px ${DISPLAY}`;
      const w = ctx.measureText(label).width + 8, top = cy - rx * 2.6;
      ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.moveTo(cx, cy - rx * 0.38); ctx.lineTo(cx, top + 7); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = color; ctx.fillRect(cx - w / 2, top - 7, w, 15);
      ctx.fillStyle = INK; ctx.textAlign = "center"; ctx.fillText(label, cx, top + 4); ctx.textAlign = "start";
    }
    if (f.disc_x != null) {
      const [dx, dy] = P(f.disc_x, f.disc_y!);
      ctx.fillStyle = DISC_COLOR; ctx.shadowColor = DISC_COLOR; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(dx, dy, 4, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
    }
  });

  return (
    <div className="relative h-full overflow-hidden bg-black">
      {data.videoUrl && !videoError && (
        <video
          key={data.videoUrl} // otro partido, otro reproductor
          ref={onVideo} // debe ser estable: con una función nueva en cada render, React lo pondría en null una y otra vez
          src={data.videoUrl}
          className="absolute inset-0 h-full w-full object-contain"
          preload="auto"
          onLoadedMetadata={(e) => setVideoSize({ w: e.currentTarget.videoWidth, h: e.currentTarget.videoHeight })}
          onError={() => setVideoError(true)}
        />
      )}
      <canvas ref={ref} className="absolute inset-0 h-full w-full pointer-events-none" />
      {!data.videoUrl && (
        <p className="absolute left-4 top-3 text-[13px] text-muted">Partido de ejemplo: las posiciones son inventadas y no hay video.</p>
      )}
      {videoError && (
        <div className="absolute inset-0 grid place-items-center px-6 text-center text-sm text-muted">
          No se encontró el video. Si lo moviste o le cambiaste el nombre, devuélvelo a su carpeta original.
        </div>
      )}
      {data.frames[frameIdx] && !h && (
        <div className="absolute left-3 top-3 rounded-md bg-bg/85 px-3 py-1.5 text-[13px]">
          En esta toma no se reconoce la cancha, así que no hay posiciones.
        </div>
      )}
    </div>
  );
}

function drawSimulatedField(ctx: CanvasRenderingContext2D, P: (x: number, y: number) => [number, number]) {
  const poly = (pts: [number, number][]) => {
    ctx.beginPath(); ctx.moveTo(...pts[0]); for (const p of pts.slice(1)) ctx.lineTo(...p); ctx.closePath();
  };
  // Pasto oscuro con franjas de 5 m en perspectiva
  for (let m = -5, i = 0; m < FIELD_L + 5; m += 5, i++) {
    poly([P(m, -3), P(m + 5, -3), P(m + 5, FIELD_W + 3), P(m, FIELD_W + 3)]);
    ctx.fillStyle = i % 2 ? "#241839" : "#1f1432"; ctx.fill();
  }
  ctx.strokeStyle = "rgba(243,238,251,0.5)"; ctx.lineWidth = 1.5;
  poly([P(0, 0), P(FIELD_L, 0), P(FIELD_L, FIELD_W), P(0, FIELD_W)]); ctx.stroke();
  for (const x of [ENDZONE, FIELD_L - ENDZONE]) {
    ctx.beginPath(); ctx.moveTo(...P(x, 0)); ctx.lineTo(...P(x, FIELD_W)); ctx.stroke();
  }
}
