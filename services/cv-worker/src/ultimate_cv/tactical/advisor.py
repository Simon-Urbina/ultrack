"""Asesor táctico: LLM en la nube bajo demanda (Groq, con Gemini como respaldo).

Ambos proveedores exponen un endpoint compatible con OpenAI, así que usamos un solo SDK.
El nivel gratuito de Groq tiene un tope diario de tokens (~200K/día para gpt-oss-120b),
por eso: (1) solo se llama cuando el usuario lo pide desde el dashboard, (2) el contexto
se resume a JSON compacto y (3) las respuestas se cachean en la tabla tactical_advice.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from openai import APIStatusError, OpenAI, RateLimitError

from ultimate_cv.config import settings

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

SYSTEM_PROMPT = (
    "Eres un entrenador experto de Ultimate Frisbee. Recibes el contexto de una jugada en JSON: "
    "posiciones en metros sobre una cancha de 100x37 m (x=0 endzone izquierda), equipo atacante, "
    "poseedor del disco, valor esperado de posesión (EPV) y opciones de pase. Responde en español, "
    "en máximo 5 viñetas concretas: qué pasó, la mejor opción de pase y por qué, y un ajuste de "
    "posicionamiento (stack, cortes, marca). No inventes datos que no estén en el contexto."
)


@dataclass
class Advice:
    text: str
    provider: str
    model: str
    tokens_used: int | None
    prompt_hash: str


def prompt_hash(context: dict) -> str:
    return hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()


def _providers() -> list[tuple[str, OpenAI, str]]:
    out = []
    if settings.groq_api_key:
        out.append(("groq", OpenAI(api_key=settings.groq_api_key, base_url=GROQ_BASE_URL), settings.groq_model))
    if settings.gemini_api_key:
        out.append(("gemini", OpenAI(api_key=settings.gemini_api_key, base_url=GEMINI_BASE_URL), settings.gemini_model))
    if not out:
        raise RuntimeError("Configura GROQ_API_KEY (o GEMINI_API_KEY) en .env")
    return out


def ask_advisor(context: dict, max_tokens: int = 600) -> Advice:
    """Pide una recomendación táctica. Si Groq devuelve 429/5xx, prueba con Gemini."""
    h = prompt_hash(context)
    user_msg = json.dumps(context, separators=(",", ":"), ensure_ascii=False)
    last_err: Exception | None = None
    for name, client, model in _providers():
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                max_tokens=max_tokens,
                temperature=0.3,
            )
            usage = resp.usage.total_tokens if resp.usage else None
            return Advice(resp.choices[0].message.content or "", name, model, usage, h)
        except (RateLimitError, APIStatusError) as e:
            last_err = e
            continue
    raise RuntimeError(f"Ningún proveedor LLM respondió: {last_err}")


def get_or_create_advice(conn, match_id: int, event_id: int | None, context: dict) -> Advice:
    """Devuelve la respuesta cacheada si existe; si no, llama al LLM y la guarda."""
    h = prompt_hash(context)
    row = conn.execute(
        "SELECT advice, provider, model, tokens_used FROM tactical_advice WHERE prompt_hash = %s", (h,)
    ).fetchone()
    if row:
        return Advice(row[0], row[1], row[2], row[3], h)
    adv = ask_advisor(context)
    conn.execute(
        "INSERT INTO tactical_advice (match_id, event_id, prompt_hash, provider, model, advice, tokens_used)"
        " VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (prompt_hash) DO NOTHING",
        (match_id, event_id, h, adv.provider, adv.model, adv.text, adv.tokens_used),
    )
    conn.commit()
    return adv
