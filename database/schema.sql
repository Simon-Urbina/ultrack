-- Esquema de PostgreSQL local para Ultimate Vision.
-- Uso:  psql -U ultimate -d ultimate_vision -f database/schema.sql
-- Coordenadas en metros sobre la cancha: 100 x 37 m, o 109,73 x 48,77 m en la UFA
-- (x: 0 = línea de fondo de la endzone izquierda, y: 0 = banda superior).

CREATE TABLE IF NOT EXISTS matches (
    id                SERIAL PRIMARY KEY,
    title             VARCHAR(255) NOT NULL,
    video_path        TEXT NOT NULL,
    fps               NUMERIC(5,2) NOT NULL,
    homography_matrix JSONB,                 -- 3x3, píxeles -> metros; NULL con cámara móvil
    team_a_name       VARCHAR(100),
    team_b_name       VARCHAR(100),
    status            VARCHAR(20) NOT NULL DEFAULT 'pending', -- pending | processing | done | error
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
-- Medidas de la cancha: 'wfdf' o 'ufa'.
ALTER TABLE matches ADD COLUMN IF NOT EXISTS field_type VARCHAR(10) NOT NULL DEFAULT 'wfdf';
-- Hacia dónde ataca el equipo A y desde qué frame: [[frame, 'left' | 'right'], ...]. NULL si no se indicó al procesar.
ALTER TABLE matches ADD COLUMN IF NOT EXISTS sides JSONB;

-- Una fila por frame procesado. players = [{id, team, x, y, has_disc}]
CREATE TABLE IF NOT EXISTS tracking_frames (
    match_id      INT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    frame_idx     INT NOT NULL,
    timestamp_sec NUMERIC(10,3) NOT NULL,
    disc_x        NUMERIC(6,2),
    disc_y        NUMERIC(6,2),
    players       JSONB NOT NULL,
    PRIMARY KEY (match_id, frame_idx)
);
-- Cámara móvil: 3x3 píxeles -> metros de ese frame. NULL con cámara fija (vale matches.homography_matrix).
ALTER TABLE tracking_frames ADD COLUMN IF NOT EXISTS homography JSONB;

CREATE TABLE IF NOT EXISTS game_events (
    id                SERIAL PRIMARY KEY,
    match_id          INT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    event_type        VARCHAR(50) NOT NULL,  -- pass | turnover | goal | pull, o un aviso: foul | pick | travel | violation | offsides | injury | call
    throw_type        VARCHAR(50),           -- backhand | forehand | hammer | scoober
    team              CHAR(1),               -- 'A' | 'B'; NULL en los avisos
    thrower_track_id  INT,
    receiver_track_id INT,
    start_frame       INT NOT NULL,
    end_frame         INT NOT NULL,
    origin_x          NUMERIC(6,2),
    origin_y          NUMERIC(6,2),
    dest_x            NUMERIC(6,2),
    dest_y            NUMERIC(6,2),
    distance_meters   NUMERIC(6,2),
    yards_gained_m    NUMERIC(6,2),          -- avance neto hacia la endzone rival (m)
    flight_time_sec   NUMERIC(6,3),
    epv_before        NUMERIC(5,4),
    epv_after         NUMERIC(5,4)
);
CREATE INDEX IF NOT EXISTS idx_game_events_match ON game_events (match_id, start_frame);

-- Caché de respuestas del LLM: el nivel gratuito de Groq tiene ~200K tokens/día,
-- así que nunca pedimos dos veces el mismo análisis.
CREATE TABLE IF NOT EXISTS tactical_advice (
    id          SERIAL PRIMARY KEY,
    match_id    INT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
    event_id    INT REFERENCES game_events(id) ON DELETE CASCADE,
    prompt_hash CHAR(64) NOT NULL UNIQUE,    -- sha256 del contexto enviado
    provider    VARCHAR(20) NOT NULL,        -- groq | gemini
    model       VARCHAR(100) NOT NULL,
    advice      TEXT NOT NULL,
    tokens_used INT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
