# Referencia técnica de Ultrack

Todo lo que necesitas para moverte por el código. Para una introducción visual, ve al [README](../README.md); para el estado por fases, a [PENDIENTES](../PENDIENTES.md); para el porqué de las decisiones, a [ARQUITECTURA](ARQUITECTURA.md).

**Contenido:** [Servicios y puertos](#servicios-y-puertos) · [Estructura](#estructura) · [Tecnologías](#tecnologías) · [Endpoints](#endpoints) · [Pipeline de visión](#pipeline-de-visión) · [Base de datos](#base-de-datos) · [Dashboard](#dashboard) · [Asesor táctico](#asesor-táctico) · [Videos](#videos) · [Dataset](#dataset-del-detector) · [Scripts](#scripts) · [Configuración](#configuración) · [Pruebas](#pruebas) · [Límites conocidos](#límites-conocidos)

## Servicios y puertos

| Servicio | Dirección | Cómo arranca |
|---|---|---|
| Dashboard (Vite) | http://localhost:5173 | `npm run dev` en `apps/web` |
| Backend (FastAPI) | http://localhost:8000 | `uv run uvicorn ultimate_api.app:app --reload --port 8000` |
| Documentación interactiva de la API | http://localhost:8000/docs | la genera FastAPI |
| PostgreSQL | `localhost:5432`, base `ultimate_vision`, rol `ultimate` | servicio de Windows |

Vite redirige `/api/*` al backend. Con la variable de entorno `API_TARGET` apunta a otra dirección.

## Estructura

```text
apps/
  api/src/ultimate_api/app.py      Todos los endpoints
  api/tests/                       Pruebas de la API
  web/src/
    App.tsx                        Distribución, marcador, transporte y atajos de teclado
    api.ts                         Cliente HTTP; convierte los NUMERIC (llegan como texto) a número
    analysis.ts                    Posesiones, hucks, alertas y EPV vigente
    geometry.ts                    Medidas de cancha, colores y álgebra de homografías
    usePlayback.ts                 Reloj único: manda el <video>, o un reloj propio en la demo
    useFrames.ts                   Descarga solo los frames cercanos al punto de reproducción
    useCanvas.ts                   Canvas que se adapta al tamaño y a la densidad de pantalla
    demo.ts                        Partido sintético, para usar el dashboard sin backend
    types.ts                       Tipos, espejo de database/schema.sql
    components/                    VideoStage, TacticalBoard, Timeline, PlayList, Logo
services/cv-worker/
  src/ultimate_cv/
    config.py                      Lee .env; medidas de la cancha
    pipeline.py                    Video → detección → tracking → eventos → base de datos
    preprocess.py                  Decide qué tramos de una transmisión son toma general
    calibration/homography.py      Píxeles ↔ metros, con 4 esquinas o con puntos sobre las líneas
    calibration/camera.py          Sigue una cámara que panea y hace zoom
    calibration/refine.py          Corrige de una vez la desviación acumulada de toda la toma
    calibration/projector.py       Homografía de cada frame, con cámara fija o móvil
    ui.py                          Lupa de las ventanas de marcado
    detectors/yolo.py              YOLO26 en FP16
    tracking/tracker.py            Mismo número por jugador, siguiéndolo en metros
    tracking/teams.py              Equipo según el color de la camiseta
    events/state_machine.py        Pases, turnovers y goles
    events/scoreboard.py            Lee el marcador de la transmisión
    events/digits.py                Encuentra los puntos en un marcador desconocido
    events/calls.py                 Lee los avisos de falta, pick, travel…
    tactical/context.py            Jugada → JSON compacto para el LLM
    tactical/advisor.py            Cliente de Groq y Gemini, con caché
    tactical/epv.py                Interfaz del modelo EPV (sin entrenar)
    db/connection.py               Conexión, COPY e inserciones
  scripts/                         Herramientas de línea de comandos
  tests/                           Pruebas de visión y eventos
  weights/                         Pesos .pt (fuera de git)
database/schema.sql                Tablas e índices
data/                              Videos, dataset y resultados (fuera de git)
```

`apps/api` y `services/cv-worker` son un workspace de uv: comparten un solo `.venv` y un `uv.lock` en la raíz. La API importa `ultimate_cv` como paquete; no hay llamadas de red entre ambos.

## Tecnologías

### Visión y datos (Python 3.11 o 3.12)

| Tecnología | Qué es | Para qué la usamos |
|---|---|---|
| PyTorch (CUDA 12.8) | Motor de redes neuronales | Ejecuta los modelos en la GPU. Se instala del índice `cu128`; el de PyPI no trae CUDA en Windows |
| Ultralytics YOLO26 | Detector de objetos | Encuentra personas y disco en cada frame, en FP16 para caber en 6 GB |
| SciPy | Optimización numérica | Ajuste global de la cámara y emparejamiento de jugadores entre frames |
| OpenCV | Visión clásica | Lee video, calcula la homografía, convierte a HSV y abre la ventana de calibración |
| scikit-learn (KMeans) | Agrupamiento | Separa los colores de camiseta en dos equipos |
| LightGBM | Árboles con gradient boosting | Modelo EPV en CPU. La interfaz existe, falta entrenarlo |
| NumPy | Arreglos numéricos | Cajas, puntos y matrices |
| psycopg 3 | Cliente de PostgreSQL | `COPY` para guardar frames en bloque |
| pydantic-settings | Configuración tipada | Carga `.env` en `settings` |
| SDK `openai` | Cliente HTTP de LLM | Habla con Groq y Gemini cambiando solo `base_url` |
| FFmpeg (con NVENC) | Procesamiento de video | Muestrea y recorta las transmisiones |
| yt-dlp | Descargador | Baja los partidos públicos |
| uv | Gestor de paquetes | Entorno, dependencias y workspace |

### Backend y base de datos

| Tecnología | Para qué la usamos |
|---|---|
| FastAPI | Endpoints, validación con Pydantic y documentación automática |
| Uvicorn | Servidor ASGI |
| PostgreSQL 16 o superior | Partidos, trayectorias (JSONB), eventos y caché del asesor |

### Dashboard

| Tecnología | Para qué la usamos |
|---|---|
| React 19 | Interfaz |
| TypeScript | Tipos compartidos con el esquema de la base |
| Vite 7 | Servidor de desarrollo, proxy y build |
| Tailwind CSS 4 | Estilos; los colores de marca están en `index.css` |
| Canvas 2D | Overlay del video y pizarra táctica |
| Fontsource | Barlow Condensed e Inter servidas en local |

## Endpoints

Base: `http://localhost:8000`. No hay autenticación: el backend está pensado solo para `localhost`.

| Método | Ruta | Devuelve |
|---|---|---|
| GET | `/api/health` | Estado y si hay un video procesándose |
| GET | `/api/matches` | Partidos, del más reciente al más antiguo |
| GET | `/api/matches/{id}` | Un partido, con su homografía y su último frame |
| GET | `/api/matches/{id}/frames?start=0&end=1800` | Posiciones por frame |
| GET | `/api/matches/{id}/events` | Eventos ordenados por frame |
| GET | `/api/matches/{id}/advice` | Análisis ya guardados; no llama al LLM |
| GET | `/api/matches/{id}/video` | El MP4, con soporte de `Range` para poder saltar |
| POST | `/api/events/{id}/advice` | Análisis táctico de un evento; llama al LLM si no está en caché |
| POST | `/api/matches/process` | Pone a procesar un video calibrado. Recibe `video_path`, `title` y, si se quiere, `light_team`, `dark_team`, `light_attacks` y `light_score` (estos dos, `left` o `right`; en un marcador de dos filas, `left` es arriba) |

**Frames.** Cada petición abarca como máximo 1800 números de frame a partir de `start` (30 s a 60 fps); ambos extremos se incluyen.

```json
[{"frame_idx": 0, "timestamp_sec": "0.000", "disc_x": "40.10", "disc_y": "18.00",
  "players": [{"id": 3, "team": "A", "x": 40.5, "y": 18.2}], "homography": null}]
```

`homography` trae la matriz de ese frame cuando la cámara se mueve. Con cámara fija es `null` y vale la del partido.

**Procesar un video.** Responde `202` de inmediato. El avance se consulta en `status` del partido.

```json
{"video_path": "C:/ruta/partido.mp4", "title": "Final 2026"}
```

| Código | Cuándo |
|---|---|
| 400 | El video no existe o no está calibrado |
| 404 | Partido, evento o archivo de video inexistente |
| 409 | Ya hay un video en la GPU (solo se procesa uno a la vez) |
| 422 | Cuerpo o parámetros con formato inválido |
| 503 | Sin clave de LLM, o ningún proveedor respondió |

## Pipeline de visión

`pipeline.process_video(video, título, proyector)` trabaja por streaming: nunca carga el video completo en memoria.

| Paso | Módulo | Detalle |
|---|---|---|
| 1. Leer | `iter_batches` | Lotes de `BATCH_SIZE` frames |
| 2. Detectar | `YoloDetector` | YOLO26s a `INFER_WIDTH` px, FP16, confianza mínima 0,25 |
| 3. Ubicar | `FieldProjector`, `people_in_field` | Centro inferior de la caja → metros. Solo siguen quienes pisan la cancha. Si el frame no se pudo ubicar, se guarda sin posiciones |
| 4. Equipos | `fit_teams`, `TeamClassifier` | Color HSV medio del torso sin pasto. Los dos colores se aprenden antes de empezar, con 60 frames repartidos por el video. `A` es siempre el equipo de camiseta más clara |
| 5. Seguir | `PlayerTracker` | En metros: empareja por distancia, velocidad y color de equipo. Se reinicia en cada corte. Quien no viste como ninguno de los dos equipos (árbitros, personal) no se guarda |
| 6. Eventos | `PossessionStateMachine` | Ver abajo |
| 7. Guardar | `copy_tracking_frames` | `COPY` cada `FLUSH_EVERY_FRAMES` frames |

**Coordenadas.** Cancha de 100 × 37 m con endzones de 18 m, o de 109,73 × 48,77 m con endzones de 18,29 m en la UFA (`matches.field_type`). `x = 0` es la línea de fondo izquierda y `y = 0` la banda superior de la imagen.

**Seguimiento de jugadores.** En la imagen, un paneo mueve a todos a la vez; en metros, cada persona solo se mueve lo que corre. Se rechaza pasar un número a alguien con el color del rival, porque los intercambios ocurrían cuando dos jugadores se marcaban de cerca y uno tapaba al otro. Comparado con ByteTrack en un minuto de cada partido:

| | British Columbia vs. Vermont | Estados Unidos vs. Colombia |
|---|---|---|
| Números distintos en la cancha | 134 → 47 | 276 → 68 |
| Tiempo con el equipo equivocado | 10 % → 4 % | 10 % → 3 % |
| Jugadores por frame (mediana) | 14 | 13 |

Los parámetros se ajustaron con esos mismos dos minutos, así que en otros partidos puede ir algo peor. Los intercambios entre compañeros de equipo no están medidos.

### Calibración

| Cámara | Pasos | Archivos junto al video |
|---|---|---|
| Fija | `calibrate.py`: marcar las 4 esquinas exteriores | `<video>.homography.json` |
| Móvil | `seguir_camara.py`, `unir_mapas.py` si quedaron varios mapas, y luego `calibrar_movil.py` | `<video>.camara.npz`, `<video>.campo.json` |

Si están los dos archivos de cámara móvil, tienen prioridad.

```mermaid
flowchart LR
    F["Frame<br/>(píxeles)"] -->|"matriz de cada frame<br/>seguir_camara.py"| M["Mapa<br/>(panorama de la cámara)"]
    M -->|"una matriz por mapa<br/>calibrar_movil.py"| C["Cancha<br/>(metros)"]
```

**Seguimiento.** Una cámara que gira y hace zoom desde un punto fijo relaciona dos frames con una homografía. Entre frames vecinos se usa flujo óptico; cada 30 frames se compara con cuadros clave (SIFT) para corregir la deriva. Un corte se detecta cuando los puntos dejan de seguir un movimiento común. En un fundido eso no pasa, así que una posición que ningún cuadro clave confirma en 1 s se anula, junto con los frames que dependían de ella. La nueva toma se busca entre los cuadros clave y, si no aparece en 15 frames, abre un mapa nuevo. El marcador y los logos se enmascaran porque están quietos en pantalla y harían pasar una toma por otra. También se descartan las coincidencias que aplastan o voltean la imagen, algo que ninguna cámara hace.

**Ajuste global.** Al terminar, `refine.py` corrige todos los cuadros clave a la vez con el modelo real de la cámara (distancia focal y giro). Sin este paso el error se acumula en los paneos largos: en Estados Unidos vs. Colombia el peor desacuerdo medido bajó de 441 a 13 px.

**Un solo mapa.** Un partido largo suele quedar repartido en varios mapas de la misma cámara, porque la luz y el zoom cambian. `unir_mapas.py` (con `join.py`) compara 160 vistas de todo el video, ajusta a la vez el giro y el zoom de las que encajan entre sí y ubica con ellas un frame cada 90. Los de en medio conservan el movimiento ya seguido. En Fury vs. Scandal pasó de 43 mapas, el mayor con el 43,7 % del video, a uno solo con el 85,4 %; las tomas que quedaron fuera y se revisaron son de otras cámaras. El desacuerdo entre frames ubicados es de 1 px de mediana y 24 px en el peor 5 %, y las 15 marcas de la cancha quedaron a menos de 0,7 m. En las tomas cerradas casi todo es pasto: por eso SIFT usa un umbral de contraste bajo y descriptores RootSIFT. En Scandal vs. GRUT las vistas unidas pasaron de 21 a 112 de 160, con el 68,9 % del video ubicado; en los ocho frames revisados, los que quedaron sin ubicar eran de otras cámaras.

**Marcas.** Un cruce de dos líneas aporta dos coordenadas y un punto sobre una línea aporta una. Hacen falta 8 en total, repartidas en varias líneas y en frames distintos del mismo mapa. Si se repite el seguimiento, las marcas siguen valiendo: la matriz se recalcula a partir de ellas.

**Precisión medida.** En los primeros 3 minutos de British Columbia vs. Vermont, con 8 marcas, el error en las marcas que no se usaron fue de hasta 0,66 m. Al repetirlo sobre un tramo de 62 s llegó a 0,78 m.

En 8 minutos de Estados Unidos vs. Colombia, con pasto seco y líneas casi borradas, el error con 4 marcas llegó a 1,65 m en la línea de gol derecha y quedó por debajo de 0,95 m en el resto. Con 7 marcas, el desajuste con las líneas es de 0,1 a 0,7 m de media y de 1,2 m como máximo; ahí ya no quedan marcas independientes para comprobarlo. Conviene contar con errores cercanos a 1 m.

### Eventos

Un jugador tiene el disco si es el más cercano, a 1,5 m o menos, durante 3 frames seguidos; si es del equipo rival, durante 1 s. Así el marcador, que defiende pegado al que lanza y a veces toca el disco en la imagen, no cuenta como turnover. Si el disco está dentro de la caja de una persona (o a media caja hacia el lado, el brazo estirado), se ubica en sus pies: a la altura de la mano, proyectado al suelo, caía a una mediana de 5,7 m del jugador más cercano y casi nunca había poseedor. Cuando cambia el poseedor:

- mismo equipo → `pass`; si recibe en la endzone que ataca → `goal`
- equipo contrario → `turnover`

Se asume que el equipo A ataca hacia `x` creciente durante todo el video.

## Base de datos

DDL en [`database/schema.sql`](../database/schema.sql).

```mermaid
erDiagram
    matches ||--o{ tracking_frames : "una fila por frame"
    matches ||--o{ game_events : "pases, turnovers, goles"
    matches ||--o{ tactical_advice : "análisis en caché"
    game_events |o--o{ tactical_advice : "explica"
    matches {
        int id PK
        varchar title
        text video_path
        numeric fps
        jsonb homography_matrix
        jsonb sides
        varchar status
    }
    tracking_frames {
        int match_id PK
        int frame_idx PK
        numeric disc_x
        numeric disc_y
        jsonb players
        jsonb homography
    }
    game_events {
        int id PK
        varchar event_type
        varchar throw_type
        char team
        numeric distance_meters
        numeric flight_time_sec
        numeric epv_before
        numeric epv_after
    }
    tactical_advice {
        int id PK
        char prompt_hash UK
        varchar provider
        text advice
        int tokens_used
    }
```

Borrar un partido borra en cascada sus frames, eventos y análisis. `status` pasa de `processing` a `done` o `error`.

El pipeline todavía no rellena `throw_type`, `epv_before` ni `epv_after`. `yards_gained_m` son metros hacia la endzone rival, y queda vacío si no se indicó la dirección de ataque. La dirección sale del marcador de la transmisión (`events/scoreboard.py`), que se lee cada medio segundo: cambia con cada punto, y cada parte empieza al contrario que la anterior: la segunda al revés que el partido y, en la UFA, cada cuarto al revés que el anterior. Un punto que suma el marcador sin que se viera el gol se guarda como gol sin jugadores ni posición. Los marcadores de repeticiones y resúmenes se ignoran porque duran poco. Los cambios de lado quedan en `matches.sides`, y con ellos el dashboard pinta la zona de gol que defiende cada equipo; si está vacío, las deja sin nombre.

Cuando un aviso tapa la parte y el reloj (GAME TO 14, SOFT CAP, UNIVERSE, HALFTIME, FINAL, GENDER RATIO), los puntos se leen igual y se mantiene la parte. Si ese marcador retrocede o salta más de 3 puntos, es la repetición de otro partido y se ignora.

**Primer partido completo.** Estados Unidos vs. Colombia (de 1:59 a 46:40 del video): salieron los 25 puntos que muestra el marcador y ninguno de más. El que ganó el partido, 14-12, la transmisión no llegó a mostrarlo; ahora se suma solo (ver abajo). La cancha quedó ubicada en el 84 % de los frames. El lado hacia donde ataca cada equipo coincide con la posición de los jugadores en 21 de los 24 goles que se pudieron comprobar. Solo se detectaron 27 pases en todo el partido: hasta entrenar el detector de la fase 06, los pases y turnovers no sirven.

Tardó 65 min en una RTX 3060 de portátil: 41 fps de media, con la GPU a 86 °C casi todo el tiempo y frenada por temperatura en el 71 % de las lecturas (de unos 1.800 a 900 MHz). No hubo errores ni bajones de potencia. La GPU solo estuvo ocupada un 46 %: el resto del tiempo espera a la CPU, que decodifica el video y sigue a los jugadores.

El marcador de Ultiworld (14 de los 19 partidos) se lee con plantillas. En cualquier otro, `events/digits.py` mira 120 cuadros de todo el video y busca dos números alineados que suban de a poco: el reloj cambia demasiado y el puesto no cambia. Compara los dígitos con las formas de 323 tipografías (`digit_shapes.npz`). Encuentra los puntos en los 19 partidos y tarda entre 45 s y 3 min por video. Límites: los dígitos deben medir al menos 16 px de alto en 1080p, y en un clip donde el marcador no cambia no se encuentra. Si el marcador muestra la parte (1st a 4th en la UFA), también se busca: un número más chico cerca de los puntos que va de 1 a 4 sin bajar. Si no la muestra, la segunda parte empieza cuando un equipo llega a 8 o, pasados 55 min desde `start_sec`, cuando alguien llega a uno más que el mejor tras el punto que se jugaba (límite de medio tiempo de la WFDF, A4.4). Ese tiempo se cuenta en el video: falla si la transmisión se salta minutos, o si el torneo usa otro límite. Sin marcador, la dirección se invierte con cada gol detectado.

Un gol detectado por el disco queda pendiente hasta que el marcador lo suma. Si pasan 30 s y el marcador sigue igual, o el punto fue del otro equipo, se guarda como pase. Si la transmisión corrige un punto ya dado, se cambia el último gol de ese equipo, aunque ya esté guardado: de 5-4 a 4-5 pasa al otro equipo, y de 5-4 a 4-4 deja de ser gol (queda como pase si se vio el lanzamiento). Solo se corrige de a un punto: si el marcador baja más, es un resumen.

Si la transmisión termina sin mostrar el punto que gana el partido, se suma al final del video para el único equipo que estaba a un punto de ganar. Se juega a 15, o a lo que diga el aviso GAME TO N de Ultiworld. Si estaban empatados a uno de ganar, no se sabe quién fue y no se suma. En la UFA, que juega por reloj, no aplica. Supone que el video llega hasta el final del partido.

La flecha blanca del marcador de Ultiworld señala a quien recibe el pull. Con ella se reconoce el que abre el partido y el de la segunda parte, que no siempre hace quien anotó el último punto. Necesita `light_score`. En los demás marcadores, el primer pull no se reconoce.

`events/calls.py` lee los avisos que Ultiworld pone sobre el reloj y los guarda como eventos sin equipo: `foul`, `pick`, `travel`, `violation`, `offsides`, `injury` y `call` (llamada sin detallar). No hay aviso de stall out.

`has_disc` solo aparece en `players` para quien tiene el disco.

#### Señas con las manos (en estudio)

Todavía no forman parte del procesamiento. Se buscaron con `yolo26s-pose` a 1920 px y 4 imágenes por segundo, desde 10 s antes hasta 2 s después de cada uno de los 116 avisos, y los 184 recortes se revisaron a ojo:

| Seña (WFDF) | Postura | Ejemplos |
|---|---|---|
| Pick | Brazos arriba, codos doblados y puños hacia la cabeza | 36, en 22 de los 37 avisos de pick |
| Juego detenido | Brazos cruzados o agitados sobre la cabeza | 25 |
| Violación | Brazos en V sobre la cabeza | 7, en 3 de los 4 avisos |
| Falta | Un brazo al frente y el otro lo golpea | 2, ninguno en los 37 avisos de falta |
| Travel | Puños que giran frente al pecho | 0; la postura se confunde con correr o sostener el disco |

En el partido completo USA–Colombia, a 2 imágenes por segundo, los brazos en alto de alguien dentro de la cancha (sin contar manos en la cabeza) coinciden con 10 de 25 goles y 8 de 30 llamadas, y salen 12 veces sin motivo. Sirven como pista, no para decidir un punto por sí solos. Una regla solo para el pick (codos doblados y a la altura de los hombros, manos separadas) se ajustó con USA–Colombia. En los recortes de los demás partidos reconoce 22 de 23 picks y confunde 8 de 51 posturas. En un partido completo falla más: en Fury–Scandal, quitando los momentos de gol, 5 de sus 11 alarmas son picks (revisadas a ojo) y encuentra 3 de los 7 avisados. Sí ve picks que la transmisión no avisa, pero también confunde violaciones, celebraciones y señas de los árbitros, así que no se usa. La pose no dice de quién es la llamada: muchos jugadores y los asesores repiten la seña.

## Dashboard

| Zona | Componente | Muestra |
|---|---|---|
| Video | `VideoStage` | Video local con anillos por jugador y estela del disco (metros → píxeles con H⁻¹) |
| Cancha desde arriba | `TacticalBoard` | Posiciones en metros y último lanzamiento |
| Jugadas | `PlayList` | Todas las jugadas, con filtros. La actual se abre con su probabilidad de gol (si existe) y el análisis del LLM |
| Estadísticas | `TeamStats` en `App.tsx` | Comparación de los equipos hasta el momento que se ve |
| Reproducción | `Transport`, `Timeline` | Controles, posesiones por equipo, goles, hucks (25 m o más) y turnovers |

**Colores.** El rosado neón es solo para el disco y lo que se pulsa. El equipo A va en celeste y el B en ámbar. Están en `index.css` y, para el canvas, en `geometry.ts`.

Atajos: `espacio` reproduce o pausa, `N` y `P` van a la jugada siguiente o anterior, `←` `→` saltan 5 s, `shift` + flecha avanza un frame. `?t=12.5` en la URL abre el partido en ese segundo. Al abrir se carga el último partido procesado. Sin backend o sin partidos, arranca con el de ejemplo.

## Asesor táctico

1. El usuario pulsa el botón de análisis sobre un evento.
2. `build_context` resume la jugada: origen, destino, distancia, EPV y posiciones de ataque y defensa.
3. Se calcula el sha256 de ese JSON. Si ya está en `tactical_advice`, se devuelve sin gastar tokens.
4. Si no, se llama a Groq (`openai/gpt-oss-120b`). Si responde con un error HTTP y hay clave de Gemini, se prueba con Gemini.
5. La respuesta se guarda.

Solo salen del equipo las coordenadas y los datos de la jugada. El video nunca se envía.

## Videos

`data/` está fuera de git. Son 19 partidos públicos a 1080p y sin audio, con unas 33 h de transmisión de las que quedan unas 11,8 h de juego.

```text
data/videos/
  crudos/                                 Transmisiones originales
  entrenamiento/{open,femenino,mixto}/    16 partidos limpios
  prueba/{open,femenino,mixto}/           3 partidos, uno por división, que nunca se usan para entrenar
```

**Limpieza.** `limpiar_videos.py` toma 2 muestras por segundo y conserva las que tienen al menos 30 % de pasto, 3 personas o más y ninguna más alta que el 28 % del cuadro. Suaviza con una ventana de 5 muestras, une huecos de hasta 1 s y descarta tramos de menos de 4 s. El rango de pasto incluye pasto seco.

Cada `<partido>.segmentos.json` guarda los rangos en segundos del video original, para poder volver al crudo.

## Dataset del detector

```text
data/dataset/
  images/{train,val}/NNN_partido.jpg      Frames a 1080p
  labels/{train,val}/NNN_partido.txt      Personas en formato YOLO (clase 0)
  disco.json                              Marcas manuales del disco, en píxeles
```

Se toman 160 frames por partido, uno al azar en cada tramo. Tres partidos completos, uno por división, quedan para validación: `open_oregon_colorado`, `femenino_scandal_grut` y `mixto_mixtape_red-flag`. El número inicial alterna los partidos, así que los primeros 500 frames ya cubren todos.

La clase 0 incluye a todas las personas, también público y árbitros. Separar a los jugadores necesita la posición en la cancha y llega en la fase 08.

## Scripts

Se ejecutan desde la raíz con `uv run python services/cv-worker/scripts/<script>`.

| Script | Qué hace |
|---|---|
| `check_gpu.py` | Comprueba que PyTorch ve la GPU y que FP16 funciona |
| `limpiar_videos.py [--solo nombre] [--analizar]` | Recorta las transmisiones a toma general. Reanudable |
| `preparar_dataset.py [--por-partido 160]` | Extrae frames de los partidos de entrenamiento y preetiqueta a las personas. Reanudable |
| `marcar_disco.py [--meta 500]` | Ventana para marcar el disco con un clic. Guarda en cada paso |
| `entrenar_detector.py [--epocas 60] [--imgsz 1280] [--lote 4]` | Entrena el detector propio (persona y disco) con las marcas de `marcar_disco.py`. Deja los pesos en `data/entreno/runs/` |
| `calibrate.py video.mp4 [--frame N]` | Marca las 4 esquinas y guarda `<video>.homography.json` |
| `seguir_camara.py video.mp4` | Sigue la cámara en todo el video. Paso previo a `calibrar_movil.py` |
| `unir_mapas.py video.mp4` | Junta en uno los mapas que dejó `seguir_camara.py`, para calibrar la cancha una sola vez. Conserva el seguimiento original en `<video>.camara_separada.npz`. Si unidos cubren menos que el mapa más grande, no cambia nada |
| `calibrar_movil.py video.mp4 [--ufa]` | Marca puntos sobre las líneas en cualquier momento y dibuja la cancha encima para comprobarla. Con `p` promedia 4 s de video: quita a los jugadores y resalta las líneas gastadas |
| `procesar_partidos.py [--estado] [--solo nombre] [--camara]` | Lleva todos los partidos por los mismos pasos, uno tras otro: sigue la cámara, une sus mapas y, si la cancha ya está calibrada, lo procesa. Los datos de cada partido están en `services/cv-worker/partidos.json`. `--estado` dice qué le falta a cada uno. Reanudable |
| `smoke_test.py video.mp4 [--frames 300] [--start 0]` | Video anotado y minimapa en `data/outputs/`, con FPS y VRAM |
| `process_video.py video.mp4 --title "..." --claro "..." --oscuro "..." --claro-ataca derecha --claro-marcador izquierda` | Pipeline completo hacia PostgreSQL. `--claro-ataca` dice hacia qué lado de la cancha ataca el equipo claro en el primer punto; sin él no se sabe si un pase avanza o es gol. `--claro-marcador` dice en qué lado del marcador de la transmisión está (`izquierda`, `derecha`, `arriba` o `abajo`); sin él no se suman los goles que no se vieron. `--desde` y `--hasta`, en segundos, limitan el proceso al partido cuando el video trae resúmenes u otro partido |

## Configuración

Copia `.env.example` a `.env`. Nunca subas `.env`.

| Variable | Valor por defecto | Uso |
|---|---|---|
| `DATABASE_URL` | `postgresql://ultimate:…@localhost:5432/ultimate_vision` | Conexión a PostgreSQL |
| `GROQ_API_KEY` | vacío | Asesor táctico |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Modelo principal |
| `GEMINI_API_KEY` | vacío | Respaldo opcional |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Modelo de respaldo |
| `DETECTOR_WEIGHTS` | `weights/ultrack_v1.pt` | Pesos del detector, relativos a `services/cv-worker`. Es `yolo26s.pt` reentrenado con `scripts/entrenar_detector.py`; con `weights/yolo26s.pt` vuelve al de COCO |
| `POSE_WEIGHTS` | `weights/yolo26s-pose.pt` | Reservado para la fase de pose |
| `INFER_WIDTH` | `1280` | Tamaño de inferencia |
| `BATCH_SIZE` | `4` | Frames por lote |
| `FLUSH_EVERY_FRAMES` | `300` | Cada cuántos frames se escribe en la base |
| `DEVICE` | `cuda:0` | GPU. Con `cpu` sirve de respaldo si la laptop limita la GPU por temperatura |

## Pruebas

```powershell
uv run pytest
```

```powershell
npm run build --prefix apps/web
```

Las pruebas cubren homografía, seguimiento de cámara, filtro de tomas, seguimiento de jugadores, equipos, máquina de eventos y validaciones de la API. El pipeline completo y el dashboard se comprobaron a mano con 62 s de un partido real, no con pruebas automáticas.

## Límites conocidos

- **Cámara móvil.** El seguimiento supone una cámara que gira sin desplazarse. No sirve con drones ni con cámaras que se mueven por la banda: esas tomas quedan en mapas aparte, sin calibrar.
- **Medidas de la cancha.** Las de la UFA se usan solo si se calibra con `calibrar_movil.py --ufa`. Con cámara fija (`calibrate.py`) todas se tratan como de 100 × 37 m.
- **Números de jugador.** Quien sale de la imagen más de 6 s, o reaparece tras un corte, recibe un número nuevo. Reconocerlo exige leer el dorsal.
- **Árbitros.** Se excluyen por el color. Uno vestido con un color parecido al de un equipo se contaría como jugador.
- **Disco.** Los pesos actuales son los genéricos de COCO, que rara vez ven el disco. Entrenar los propios es la fase 06.
- **Cambio de lado.** La dirección de ataque no cambia después de cada gol.
