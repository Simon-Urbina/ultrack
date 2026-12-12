# Ultimate Frisbee Tactical & Computer Vision Analytics Platform

## 1. Resumen Ejecutivo y Objetivo
Plataforma de analítica táctica y visión por computadora para **Ultimate Frisbee** diseñada para ejecutarse en entorno **local (`localhost`)** sobre hardware de consumo (Intel Core i7-11800H, 16 GB RAM, NVIDIA RTX 3060 6 GB VRAM), delegando únicamente la inferencia de lenguaje natural a la **API de Groq** para preservar la memoria de video (VRAM) para los modelos de visión.

### Objetivos Técnicos
1. **Percepción y Calibración Espacial:** Detectar y rastrear continuamente el disco y los 14 jugadores en cancha desde tomas laterales elevadas (4K/60fps), proyectando sus coordenadas `(x, y)` a una cancha reglamentaria virtual ($100\text{ m} \times 37\text{ m}$) mediante homografía.
2. **Clasificación Biomecánica y Métricas de Vuelo:** Identificar el tipo de lanzamiento (*backhand*, *forehand/flick*, *hammer*, *scoober*, *pull*) usando estimación de pose en el lanzador, además de calcular distancia efectiva, tiempo de vuelo y ganancia de yardas.
3. **Motor de Decisión Táctica (Asesor IA):** Modelar la probabilidad de anotar en cada instante de la posesión (EPV) y generar recomendaciones tácticas accionables mediante la API de Groq.

---

## 2. Arquitectura del Sistema (Local-First + Groq API)

El sistema corre en `localhost` bajo una arquitectura desacoplada y optimizada para no superar los **6 GB de VRAM** ni los **16 GB de RAM**:

```text
[Video Local: MP4 4K/60fps en SSD]
               │
               ▼ (Streaming frame-a-frame para bajo consumo de RAM)
┌─────────────────────────────────────────────────────────┐
│ 1. CAPA DE CALIBRACIÓN ESPACIAL (CPU / OpenCV)          │
│    - Detección de esquinas de endzone / líneas           │
│    - Matriz de Homografía (Píxeles -> Metros 100x37m)   │
└─────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│ 2. PIPELINE DE VISIÓN POR COMPUTADORA (RTX 3060 - FP16) │
│    - Tracking de Jugadores (YOLOv11s + ByteTrack)       │
│    - Clustering HSV de camisetas (Equipo A vs Equipo B) │
│    - Tracking de Disco (TrackNet / YOLO + Crops)        │
│    - Pose 2D (RTMPose) SOLO en el poseedor del disco    │
└─────────────────────────────────────────────────────────┘
               │
               ▼ (Bulk Inserts vía COPY/psycopg3)
┌─────────────────────────────────────────────────────────┐
│ 3. PERSISTENCIA LOCAL (PostgreSQL en localhost)         │
│    - Tablas relacionales de partidos, eventos y pases   │
│    - Series temporales de trayectorias (x, y)           │
└─────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│ 4. MOTOR TÁCTICO Y ASESOR IA                            │
│    - Modelo EPV local (LightGBM en CPU)                 │
│    - API de Groq (Llama-3.3-70B) para asesoría táctica  │
└─────────────────────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────────────────┐
│ 5. DASHBOARD WEB LOCAL (Bun + Hono + React 19)          │
│    - Reproductor local sincronizado con Minimapa 2D     │
│    - Chat/Panel de recomendaciones tácticas en vivo     │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Stack Tecnológico y Presupuesto de Hardware

### Restricciones y Optimizaciones de Hardware (Target: RTX 3060 6GB + 16GB RAM)
* **Precisión Mixta Obligatoria (`FP16`):** Todos los modelos PyTorch/Ultralytics deben ejecutarse con `half=True` para mantener el uso de VRAM por debajo de **4.2 GB**.
* **Procesamiento por Flujo (Generators):** Prohibido cargar videos completos en RAM. Leer frame a frame con `cv2.VideoCapture` / `PyAV` en lotes pequeños (`batch_size=4` u `8`) y volcar a PostgreSQL cada ~300 frames.
* **Resolución Dinámica:** Ejecutar tracking global de jugadores a `1280x720` y extraer recortes (`crops` de `640x640`) a resolución nativa 4K únicamente alrededor de la región de interés del disco.
* **Cero VRAM para LLM:** El asesor táctico consume la **API de Groq** (`GROQ_API_KEY`), evitando levantar modelos locales pesados en Ollama que competirían por la GPU.

### Stack por Módulo
* **Visión y ML (Python 3.11+):** `PyTorch` (CUDA), `Ultralytics` (`YOLOv11s`), `supervision` (`ByteTrack`), `OpenCV`, `LightGBM`.
* **Base de Datos Local:** **PostgreSQL 16+** instalado nativamente en `localhost` (puerto `5432`) usando `psycopg` (v3) o `asyncpg` para inserciones masivas rápidas.
* **Worker de Inferencia:** `FastAPI` local encargado de orquestar la cola de procesamiento de video en segundo plano.
* **Backend API Gateway:** `Bun` + `Hono` (TypeScript) corriendo en `localhost:3000`, conectado a PostgreSQL local y al SDK oficial de `groq-sdk`.
* **Frontend:** `React 19` + `TypeScript` + `Vite` + `Tailwind CSS v4` + `HTML5 Canvas` (60 FPS).

---

## 4. Estructura del Monorepo

```text
ultimate-vision/
├── apps/
│   ├── web/                  # Frontend React 19 + TypeScript + Tailwind v4
│   ├── api/                  # API Gateway Bun + Hono + Groq SDK + Postgres client
│   └── cv-worker/            # Pipeline Python (FastAPI + PyTorch + OpenCV)
│       ├── src/
│       │   ├── calibration/  # Homografía y detección de líneas de cancha
│       │   ├── detectors/    # Wrappers FP16 de YOLOv11, TrackNet y RTMPose
│       │   ├── tracking/     # ByteTrack + asignación de equipos por color HSV
│       │   ├── events/       # Máquina de estados (posesión, pase, turnover, gol)
│       │   ├── tactical/     # Modelo EPV (LightGBM) y serializador de contexto para Groq
│       │   └── db/           # Conexión PostgreSQL local y bulk-inserts
│       ├── weights/          # Pesos entrenados (.pt, .engine TensorRT)
│       └── scripts/          # Utilidades de dataset y entrenamiento
├── packages/
│   └── shared-types/         # Tipos TypeScript compartidos (eventos, coordenadas)
├── database/
│   └── schema.sql            # DDL de PostgreSQL local
├── .env.example              # DATABASE_URL=postgresql://..., GROQ_API_KEY=...
└── PROJECT_BLUEPRINT.md
```

---

## 5. Esquema Inicial de PostgreSQL Local (`database/schema.sql`)

```sql
CREATE TABLE matches (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    video_path TEXT NOT NULL,
    fps NUMERIC(5,2) NOT NULL,
    homography_matrix JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE tracking_frames (
    match_id INT REFERENCES matches(id) ON DELETE CASCADE,
    frame_idx INT NOT NULL,
    timestamp_sec NUMERIC(10,3) NOT NULL,
    disc_x NUMERIC(6,2),
    disc_y NUMERIC(6,2),
    players JSONB NOT NULL, -- [{id, team, x, y, has_disc}]
    PRIMARY KEY (match_id, frame_idx)
);

CREATE TABLE game_events (
    id SERIAL PRIMARY KEY,
    match_id INT REFERENCES matches(id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL, -- 'pass', 'turnover', 'goal', 'pull'
    throw_type VARCHAR(50),          -- 'backhand', 'forehand', 'hammer', 'scoober'
    start_frame INT NOT NULL,
    end_frame INT NOT NULL,
    origin_x NUMERIC(6,2),
    origin_y NUMERIC(6,2),
    dest_x NUMERIC(6,2),
    dest_y NUMERIC(6,2),
    distance_meters NUMERIC(6,2),
    epv_before NUMERIC(5,4),
    epv_after NUMERIC(5,4),
    tactical_feedback TEXT
);
```

---

## 6. Estrategia de Datos y Entrenamiento

1. **Fase 1: Percepción Visual (12–15 partidos variados)**
   * Extraer ~2,500 fotogramas de partidos públicos (UFA, WFDF en YouTube) y grabaciones propias.
   * Aplicar *Active Learning*: etiquetar 500 frames manualmente, entrenar `YOLOv11s` base en la RTX 3060, auto-etiquetar los siguientes 2,000 y corregir detecciones fallidas del disco.
2. **Fase 2: Clasificación Biomecánica (Grabaciones controladas)**
   * Grabar series de 20–30 repeticiones por tipo de lanzamiento (*forehand*, *backhand*, *hammer*, *scoober*) desde ángulo lateral.
   * Extraer secuencias de 30–45 frames de keypoints (muñeca, codo, hombro, cadera) previas a la liberación del disco para entrenar un clasificador ligero (`1D-CNN`).
3. **Fase 3: Minería Masiva para el Asesor Táctico (60–100+ partidos)**
   * Procesar automáticamente 60–100 partidos completos descargados de YouTube para poblar PostgreSQL con $>15,000$ pases reales.
   * Aplicar *Data Augmentation* geométrico (reflexión horizontal y vertical de la cancha) para cuadruplicar los registros y entrenar el modelo `LightGBM` de Valor Esperado de Posesión (`EPV`), el cual alimentará los prompts estructurados enviados a **Groq**.

---

## 7. Roadmap de Implementación (Para Claude Code)

- [ ] **Paso 1 (Setup & DB Local):** Inicializar estructura del monorepo, crear `database/schema.sql` para PostgreSQL local y configurar el entorno Python (`uv` o `venv`) con PyTorch CUDA verificando disponibilidad de la RTX 3060.
- [ ] **Paso 2 (Calibración por Homografía):** Implementar script OpenCV para marcar las 4 esquinas de la cancha en el primer frame y proyectar coordenadas `(x, y)` al plano virtual de $100\text{ m} \times 37\text{ m}$.
- [ ] **Paso 3 (Pipeline de Visión Optimizado en VRAM):** Implementar detección y tracking (`YOLOv11s` en `FP16` + `ByteTrack`) leyendo video por streaming de frames y guardando trayectorias en `tracking_frames` (PostgreSQL).
- [ ] **Paso 4 (Detección de Eventos y Métricas):** Implementar máquina de estados para detectar posesiones, pases completados, distancias en metros y *turnovers*, guardándolos en `game_events`.
- [ ] **Paso 5 (Dashboard Local + Integración Groq):** Construir el backend en `Bun + Hono` conectado a PostgreSQL y Groq API, junto con el frontend `React 19 + Canvas` que sincroniza el video local con el minimapa táctico 2D.
- [ ] **Paso 6 (Pose del Lanzador y Modelo EPV):** Añadir estimación de pose en el jugador con disco y entrenar el modelo predictivo `LightGBM` con los partidos minados.