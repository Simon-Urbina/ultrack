<div align="center">

<img src="apps/web/public/favicon.svg" width="72" alt="Logo de Ultrack">

# Ultrack

**Convierte el video de un partido de Ultimate Frisbee en un mapa táctico.**

![Estado](https://img.shields.io/badge/estado-en_desarrollo-FF3EA5?labelColor=150C22)
![Python](https://img.shields.io/badge/Python-3.11_|_3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

[Qué hace](#-qué-hace) · [Cómo funciona](#-cómo-funciona) · [Tecnologías](#-tecnologías) · [Pruébalo](#-pruébalo) · [Estado](#-estado)

<img src="docs/capturas/ultrack-10.6.png" alt="Dashboard de Ultrack: video con los jugadores marcados, cancha desde arriba, lista de jugadas y línea de tiempo" width="100%">

<sub>El dashboard en modo demostración, con un partido sintético.</sub>

</div>

## 🥏 Qué hace

En Ultimate, dos equipos de siete avanzan un disco a pases hasta la zona de gol. Quien tiene el disco no puede correr, así que todo depende de **a quién, cuándo y cómo se lanza**. Ultrack busca medir esas decisiones a partir de un video.

| 👀 Ver | 📐 Medir | 🧠 Entender |
|---|---|---|
| Sigue a los 14 jugadores y el disco | Pasa de píxeles a metros en una cancha de 100 × 37 m | Estima la probabilidad de gol y explica la jugada |

Corre **en tu computador**, con una GPU de 6 GB. Solo el asesor táctico usa la nube, y recibe coordenadas, nunca el video.

## 🔍 Cómo funciona

```mermaid
flowchart LR
    V([🎥 Video]) --> D[Detectar<br/>YOLO26]
    D --> H[Ubicar en metros<br/>Homografía]
    H --> T[Seguir a cada jugador<br/>posición · velocidad · color]
    T --> E[Reconocer eventos<br/>pase · turnover · gol]
    E --> DB[(PostgreSQL)]
    DB --> W[📊 Dashboard]
    DB -. bajo demanda .-> L[🧠 Asesor<br/>Groq]
    L -.-> W
```

El truco central es la **homografía**: a partir de las líneas de la cancha se calcula cómo pasar de la perspectiva de la cámara a una vista desde arriba. Cuando la cámara gira o hace zoom, se recalcula en cada cuadro.

```mermaid
flowchart LR
    A["Jugador en el video<br/>(1240, 615) px"] --> B{{"Homografía<br/>matriz 3×3"}} --> C["Jugador en la cancha<br/>(64.2, 18.5) m"]
```

### Leer una jugada

<img src="docs/capturas/ultrack-19.8.png" alt="Un hammer interceptado: la probabilidad de gol cae de 77 % a 0" width="100%">

En este ejemplo de la demo, un *hammer* forzado cerca de la zona de gol termina en turnover. La probabilidad de anotar cae de 77 % a 0 y el asesor señala la opción más segura.

<details>
<summary><b>Glosario rápido</b></summary>

| Término | Significado |
|---|---|
| **Huck** | Pase largo; aquí, de 25 m o más |
| **Turnover** | Pérdida del disco |
| **Backhand, forehand, hammer, scoober** | Formas de lanzar |
| **Endzone** | Zona de gol, de 18 m de fondo |
| **EPV** | Probabilidad de que la posesión termine en gol |

</details>

## 🧰 Tecnologías

| Capa | Herramientas |
|---|---|
| **Visión** | PyTorch · YOLO26 · OpenCV |
| **Análisis** | SciPy · scikit-learn · LightGBM |
| **Backend** | FastAPI · PostgreSQL · psycopg |
| **Dashboard** | React 19 · TypeScript · Vite · Tailwind CSS · Canvas |
| **Asesor** | Groq `gpt-oss-120b`, con Gemini de respaldo |

Qué hace cada una, los endpoints y la base de datos están en la [referencia técnica](docs/TECNICO.md).

## 🚀 Pruébalo

### Solo la demo

Basta con Node 20.19+ o 22.12+. No necesitas GPU, base de datos ni claves.

```powershell
cd apps/web
npm install
npm run dev
```

Abre <http://localhost:5173> y pulsa `espacio`.

<details>
<summary><b>Instalación completa (Windows + GPU NVIDIA)</b></summary>

Necesitas PostgreSQL 16+, Python 3.11 o 3.12, [uv](https://docs.astral.sh/uv/), Node y FFmpeg. Los comandos se ejecutan desde la raíz.

**1. Configuración.** Copia `.env.example` a `.env` y rellena `DATABASE_URL`. `GROQ_API_KEY` solo hace falta para el asesor.

**2. Base de datos.** Ajusta la ruta a tu versión y usa tu propia contraseña.

```powershell
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -h localhost -c "CREATE ROLE ultimate LOGIN PASSWORD 'tu_clave';" -c "CREATE DATABASE ultimate_vision OWNER ultimate;"
```

```powershell
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U ultimate -h localhost -d ultimate_vision -f database/schema.sql
```

**3. Entorno de Python.** Incluye PyTorch con CUDA.

```powershell
uv sync
```

```powershell
uv run python services/cv-worker/scripts/check_gpu.py
```

**4. Backend.**

```powershell
uv run uvicorn ultimate_api.app:app --reload --port 8000
```

**5. Tu video.** Si la cámara se mueve, primero se sigue su movimiento y luego marcas unos puntos sobre las líneas.

```powershell
uv run python services/cv-worker/scripts/seguir_camara.py ruta/partido.mp4
```

```powershell
uv run python services/cv-worker/scripts/calibrar_movil.py ruta/partido.mp4
```

Con cámara fija y las cuatro esquinas visibles basta `calibrate.py` en lugar de esos dos pasos.

```powershell
uv run python services/cv-worker/scripts/process_video.py ruta/partido.mp4 --title "Mi partido" --claro "Equipo de camiseta clara" --oscuro "Equipo de camiseta oscura" --claro-ataca derecha --claro-marcador izquierda
```

</details>

## 🧭 Estado

```mermaid
flowchart LR
    A["✅ Base, calibración<br/>y dashboard"] --> B["✅ 19 partidos<br/>limpios"] --> C["🔨 Detector propio<br/>de disco"] --> D["⏳ Cámara móvil<br/>y eventos"] --> E["⏳ Pose, EPV<br/>y asesor real"]
```

El dashboard ya funciona con datos de demostración. Falta que la visión alcance la precisión necesaria en partidos reales; ese es el trabajo actual. El detalle está en [PENDIENTES](PENDIENTES.md).

## 📚 Más información

- [Referencia técnica](docs/TECNICO.md): rutas, endpoints, módulos y configuración
- [Pendientes](PENDIENTES.md): fases hechas, en curso y por hacer
- [Decisiones de arquitectura](docs/ARQUITECTURA.md) y [diseño original](docs/PROJECT_BLUEPRINT.md)

<sub>Los videos de los partidos pertenecen a sus autores y no se incluyen en el repositorio.</sub>
