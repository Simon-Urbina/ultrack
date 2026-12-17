export const FIELD_L = 100;
export const FIELD_W = 37;
export const ENDZONE = 18;
/** Medidas de la cancha según matches.field_type. */
export const FIELDS = {
  wfdf: { length: FIELD_L, width: FIELD_W, endzone: ENDZONE },
  ufa: { length: 109.73, width: 48.77, endzone: 18.29 },
  futbol: { length: 111.25, width: 45.72, endzone: 16.46 },
};
export const HUCK_MIN_M = 25;

// Los mismos valores que index.css: el canvas no lee variables CSS.
export const TEAM_COLOR = { A: "#6FD8FF", B: "#FFC145", "?": "#8B7FA6" } as const;
export const TEAM_RGB = { A: "111,216,255", B: "255,193,69" } as const;
export const DISC_COLOR = "#FF3EA5";
export const DISC_RGB = "255,62,165";
export const INK = "#150C22";
export const DISPLAY = "'Barlow Condensed', 'Arial Narrow', sans-serif";

export type Mat3 = number[][];

export function applyH(h: Mat3, x: number, y: number): [number, number] {
  const w = h[2][0] * x + h[2][1] * y + h[2][2];
  return [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w];
}

export function invert3(m: Mat3): Mat3 {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error("Homografía no invertible");
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}

/** Homografía que lleva 4 puntos src a 4 puntos dst (equivalente a cv2.getPerspectiveTransform). */
export function homographyFrom4(src: [number, number][], dst: [number, number][]): Mat3 {
  const A: number[][] = [];
  for (let k = 0; k < 4; k++) {
    const [x, y] = src[k], [u, v] = dst[k];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  // Eliminación gaussiana con pivoteo parcial sobre la matriz aumentada 8x9.
  for (let col = 0; col < 8; col++) {
    let piv = col;
    for (let r = col + 1; r < 8; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const f = A[r][col] / A[col][col];
      for (let c = col; c < 9; c++) A[r][c] -= f * A[col][c];
    }
  }
  const s = A.map((row, i) => row[8] / row[i]);
  return [[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], 1]];
}

/** Minutos y segundos, como en un reproductor: 4:07 */
export function fmtClock(sec: number): string {
  const s = Math.floor(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export const fmtNum = (v: number, decimals = 0) =>
  v.toLocaleString("es", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
