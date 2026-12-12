# Decisiones de arquitectura

Cambios respecto al blueprint original (diciembre 2026):

| Tema | Blueprint | Ahora | Motivo |
|---|---|---|---|
| LLM | Groq `Llama-3.3-70B` | Groq `openai/gpt-oss-120b`, respaldo Gemini Flash-Lite | Llama 3.3 tiene estado dudoso en el plan gratuito; gpt-oss-120b es más capaz y gratis. Ollama descartado: con 6 GB solo cabrían modelos ~4B y competirían con la visión por la GPU. |
| Llamadas al LLM | por evento | bajo demanda desde el dashboard + caché en `tactical_advice` | Tope de ~200K tokens/día del plan gratuito. |
| SDK LLM | `groq-sdk` | SDK `openai` con `base_url` | Groq y Gemini son compatibles con OpenAI: un solo cliente y cambio de proveedor por configuración. |
| Detector | YOLOv11s | YOLO26s (configurable en `.env`) | Sucesor directo en Ultralytics (ene 2026), misma API, más rápido en GPU pequeñas. |
| Pose | RTMPose | YOLO26-pose (configurable) | Evita instalar MMPose/MMCV, que dan problemas en Windows; misma librería que el detector. |
| Esquema BD | 3 tablas | + `team`, `thrower/receiver_track_id`, `yards_gained_m`, `flight_time_sec`, `status`, tabla `tactical_advice` e índice por partido | Métricas que pide el blueprint y caché del LLM. |
| Backend | Bun + Hono + FastAPI | Solo FastAPI (`apps/api/src/ultimate_api/app.py`, puerto 8000) | Decidido por Simón el 2026-12-08: un solo lenguaje de servidor, una conexión a la BD y sin paquete de tipos compartidos. |
