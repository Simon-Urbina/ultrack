# Pendientes

Registro de avance por fases. El número de cada fase encabeza sus commits: `06 - Descripción`.

**Ahora:** fase 09, eventos. El primer partido completo ya está en el dashboard. La fase 06 sigue: el disco ya está marcado en 2.560 frames y se entrena la primera versión del detector (`entrenar_detector.py`).

| Fase | Tema | Estado |
|---|---|---|
| [01](#01--base-del-proyecto) | Base del proyecto | ✅ Hecho |
| [02](#02--calibración-con-cámara-fija) | Calibración con cámara fija | ✅ Hecho |
| [03](#03--backend-y-dashboard) | Backend y dashboard | ✅ Hecho |
| [04](#04--dataset-de-partidos) | Dataset de partidos | ✅ Hecho |
| [05](#05--documentación) | Documentación | ✅ Hecho |
| [06](#06--detector-propio) | Detector propio de jugadores y disco | 🔨 En curso |
| [07](#07--cámara-móvil) | Calibración con cámara móvil | 🔨 En curso |
| [08](#08--primer-partido-real-completo) | Primer partido real completo | 🔨 En curso |
| [09](#09--eventos-completos) | Eventos completos | 🔨 En curso |
| [10](#10--pose-y-tipo-de-lanzamiento) | Pose y tipo de lanzamiento | ⏳ Por hacer |
| [11](#11--probabilidad-de-gol-epv) | Probabilidad de gol (EPV) | ⏳ Por hacer |
| [12](#12--asesor-con-datos-reales) | Asesor con datos reales | ⏳ Por hacer |

## ✅ Hecho

### 01 · Base del proyecto

- [x] Monorepo con un solo entorno de Python (uv) y PyTorch con CUDA
- [x] Esquema de PostgreSQL y rol propio de la aplicación
- [x] Código base del pipeline: detección, seguimiento, equipos y guardado

### 02 · Calibración con cámara fija

- [x] Marcar las 4 esquinas y convertir píxeles a metros
- [x] Prueba visual con video anotado y minimapa

### 03 · Backend y dashboard

- [x] API de partidos, frames, eventos, video y cola de procesamiento
- [x] Asesor con Groq, respaldo en Gemini y caché
- [x] Dashboard Ultrack con video, pizarra, línea de tiempo y modo demo
- [x] Interfaz más clara: lista de jugadas con filtros, sin siglas y con rosado neón

### 04 · Dataset de partidos

- [x] 19 partidos descargados: 16 de entrenamiento y 3 de prueba
- [x] Filtro que conserva las tomas generales, también con pasto seco
- [x] De unas 33 h de transmisión a unas 11,8 h útiles

### 05 · Documentación

- [x] README, pendientes y referencia técnica
- [x] Repositorio git con commits por fase

## 🔨 En curso

### 06 · Detector propio

El modelo genérico ve bien a las personas, pero no distingue jugadores de público. Con una confianza de 0,25 o más solo reconoció un disco en 9 de 64 frames de muestra.

- [x] Buscar la clase "frisbee" del modelo; antes se buscaba "balón" y aparecían conos
- [x] Extraer 2.560 frames variados de los 16 partidos de entrenamiento
- [x] Preetiquetar a los jugadores de forma automática
- [x] Herramienta para marcar el disco con un clic
- [x] **Simón:** marcar el disco en los 2.560 frames (1.573 con disco, 941 sin disco visible, 46 saltados)
- [ ] Entrenar la primera versión y medirla
- [ ] Usarla para etiquetar el resto, corregir los fallos y reentrenar
- [ ] Medir la versión final en los 3 partidos de prueba

### 07 · Cámara móvil

En los 19 partidos la cámara panea y hace zoom, y casi nunca se ve la cancha entera. Una sola calibración por video no sirve.

- [x] Detectar los cortes entre tomas
- [x] Seguir el movimiento de cámara y actualizar la homografía en cada frame
- [x] Corregir la deriva comparando con cuadros clave
- [x] Herramienta para ubicar la cancha marcando puntos sobre sus líneas
- [x] Guardar la homografía por frame y usarla en el dashboard
- [x] Medir el error en metros: hasta 0,78 m en marcas no usadas para calibrar, en un partido
- [x] Repetir la medición en otro partido, con pasto seco y otra cámara: de 0,1 a 0,7 m de media, hasta 1,65 m en el peor punto
- [x] Evitar que se mezclen cámaras distintas en fundidos y cortes
- [x] Corregir la desviación que se acumula en los paneos largos
- [x] Vista promediada en la herramienta de calibración (tecla `p`), para ver líneas que casi no se distinguen
- [x] Usar las medidas reales de la cancha en los partidos de la UFA (`calibrar_movil.py --ufa`)
- [ ] Comprobarlas calibrando el partido Empire–Breeze

### 08 · Primer partido real completo

- [x] Procesar un partido de principio a fin y verlo en el dashboard: Estados Unidos vs. Colombia, 44 min 41 s de juego en 65 min
- [x] Comparar sus goles con el marcador del video: los 25 puntos que muestra, y ninguno inventado
- [x] Un solo comando para que los demás partidos pasen por los mismos pasos (`procesar_partidos.py`)
- [x] Segundo partido completo: British Columbia vs. Vermont, en 46 min. Sus 20 goles coinciden con los del marcador
- [x] Unir en un solo mapa los trozos en que queda la cámara de un partido largo (`unir_mapas.py`)
- [x] Seguir la cámara en los otros 17 partidos
- [x] Calibrar la cancha y anotar hacia dónde ataca cada equipo en 16 de ellos. Bogotá vs. Valle (Interligas) queda fuera por decisión de Simón: no se pudo unir su cámara y las líneas casi no se ven
- [x] Procesarlos: 18 de 19 partidos en el dashboard
- [ ] Comparar sus goles con el marcador. Se procesaron antes de leer el punto final y las correcciones del marcador: en varios falta el punto que gana el partido (por ejemplo 14-6 en partidos a 15)
- [ ] Sumar el punto que gana el partido cuando la transmisión termina sin ponerlo en el marcador
- [ ] Excluir a entrenadores y consejeros que pasan por delante de la cámara
- [x] Probar 62 s reales de punta a punta, hasta el dashboard
- [x] Reiniciar seguimiento y posesión en cada corte
- [x] Excluir público y banca
- [x] Seguir a los jugadores en metros: de 134 a 47 números distintos en 62 s
- [x] Excluir a los árbitros por el color de su camiseta
- [ ] Reconocer a quien sale de la imagen y vuelve, por ejemplo leyendo el dorsal
- [x] Guardar los nombres de los equipos y quién tiene el disco
- [x] Cargar los frames por partes en partidos largos

## ⏳ Por hacer

### 09 · Eventos completos

- [x] Reconocer el pull: lanzamiento de 25 m o más del equipo que acaba de anotar
- [x] Cambiar la dirección de ataque después de cada gol
- [x] Calcular el avance neto de cada pase
- [ ] Comprobar en un partido real los goles y pulls que se detectan por el disco (por ahora solo con pruebas simuladas)
- [x] Leer el marcador de la transmisión: corrige la dirección de ataque y suma los goles que no se vieron
- [x] Leer marcadores de cualquier diseño, sin decirle dónde están los puntos (encontrados en los 19 partidos)
- [x] Quitar un gol si el marcador no lo suma
- [x] Leer el marcador cuando un aviso tapa el reloj (GAME TO 14, SOFT CAP, UNIVERSE, HALFTIME, FINAL)
- [x] Mostrar en la cancha qué zona de gol defiende cada equipo en cada punto
- [x] Leer los avisos de falta, pick, travel, violación, offside y lesión que muestra la transmisión
- [ ] Medio tiempo por reloj y cuartos de la UFA en marcadores que no son de Ultiworld. En la UFA cada cuarto empieza con los lados y el pull contrarios a los del anterior
- [ ] Cambiar el gol ya guardado cuando la transmisión corrige el marcador
- [ ] Decidir sin marcador si hubo punto, con las señas de los jugadores (necesita la pose de la fase 10)
- [ ] Reconocer el stall out, que la transmisión no avisa: conteo de 10 s del defensor y cambio de posesión sin pase
- [x] Saber quién hace el pull que abre el partido y la segunda parte, con la flecha del marcador de Ultiworld
- [ ] Comprobar los turnovers con el aviso «BREAK CHANCE» del marcador
- [ ] Comparar los eventos detectados con un conteo manual

### 10 · Pose y tipo de lanzamiento

- [ ] Estimar la pose del jugador que lanza
- [x] Buscar ejemplos de señas junto a los 116 avisos de los 14 partidos de Ultiworld: 36 de pick, 25 de juego detenido, 7 de violación y 2 de falta
- [ ] Reunir más ejemplos de falta, y los primeros de travel, gol, stall out, dentro y fuera
- [x] Probar una regla para el pick: buena en recortes, pero en Fury–Scandal 6 de sus 11 avisos son falsos. No se usa
- [ ] Reconocer las señas. Los brazos en alto solos no alcanzan: en USA–Colombia aparecen en 10 de 25 goles y 8 de 30 llamadas, con 12 falsas alarmas
- [ ] Grabar 20 a 30 repeticiones por tipo de lanzamiento
- [ ] Entrenar el clasificador: backhand, forehand, hammer y scoober

### 11 · Probabilidad de gol (EPV)

- [ ] Procesar los partidos para reunir pases reales (meta: 15.000)
- [ ] Entrenar el modelo y comprobar que sus probabilidades son fiables
- [ ] Guardar el EPV de antes y después de cada lanzamiento

### 12 · Asesor con datos reales

- [ ] Incluir las opciones de pase en el contexto
- [ ] Revisar los consejos con alguien que entrene Ultimate
