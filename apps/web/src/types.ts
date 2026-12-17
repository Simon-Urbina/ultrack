// Tipos compartidos con el backend (espejo de database/schema.sql).
export type Team = "A" | "B" | "?";

export interface PlayerPos {
  id: number;
  team: Team;
  x: number; // metros, 0..100
  y: number; // metros, 0..37
  has_disc?: boolean;
}

export interface TrackingFrame {
  frame_idx: number;
  timestamp_sec: number;
  disc_x: number | null;
  disc_y: number | null;
  players: PlayerPos[];
  /** Cámara móvil: homografía propia de este frame. */
  homography?: number[][] | null;
}

/** Avisos de la transmisión: el juego se detuvo. No dicen de qué equipo es la llamada. */
export type Call = "foul" | "pick" | "travel" | "violation" | "offsides" | "injury" | "call";

export interface GameEvent {
  id: number;
  event_type: "pass" | "turnover" | "goal" | "pull" | Call;
  throw_type: string | null;
  team: "A" | "B" | null;
  thrower_track_id: number | null;
  receiver_track_id: number | null;
  start_frame: number;
  end_frame: number;
  origin_x: number | null;
  origin_y: number | null;
  dest_x: number | null;
  dest_y: number | null;
  distance_meters: number | null;
  flight_time_sec: number | null;
  /** Metros hacia la endzone rival; negativo si el disco va hacia atrás. */
  yards_gained_m: number | null;
  epv_before: number | null;
  epv_after: number | null;
}

export interface MatchSummary {
  id: number;
  title: string;
  fps: number;
  status: string;
}

/** Todo lo que el dashboard necesita de un partido, venga del backend o del modo demo. */
export interface MatchData {
  id: number | "demo";
  title: string;
  fps: number;
  durationSec: number;
  teamA: string;
  teamB: string;
  /** 3x3 píxeles -> metros (como se guarda en matches.homography_matrix). */
  homography: number[][] | null;
  /** Tamaño en píxeles del video al que corresponde la homografía (solo demo; en real sale del <video>). */
  frameSize: { w: number; h: number } | null;
  videoUrl: string | null;
  field: "wfdf" | "ufa" | "futbol";
  /** Hacia dónde ataca el equipo A desde cada frame; null si no se sabe. */
  sides: [frame: number, side: "left" | "right"][] | null;
  frames: TrackingFrame[];
  events: GameEvent[];
  advice: Record<number, string>;
}
