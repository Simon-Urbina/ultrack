"""Configuración leída de variables de entorno / .env en la raíz del repo."""
from pathlib import Path
from typing import NamedTuple

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]
WORKER_ROOT = Path(__file__).resolve().parents[2]

# Cancha reglamentaria WFDF: 100 m x 37 m, endzones de 18 m.
FIELD_LENGTH_M = 100.0
FIELD_WIDTH_M = 37.0
ENDZONE_DEPTH_M = 18.0


class Field(NamedTuple):
    length: float
    width: float
    endzone: float


# La de la UFA mide 120 x 53 1/3 yardas, con endzones de 20 (reglamento 2025, 2.1.1).
FIELDS = {"wfdf": Field(FIELD_LENGTH_M, FIELD_WIDTH_M, ENDZONE_DEPTH_M), "ufa": Field(109.73, 48.77, 18.29),
          # Cancha de fútbol de Empire vs. Breeze: endzones hasta la línea del área (18 yd), largo medido con la cámara.
          "futbol": Field(111.25, 45.72, 16.46)}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://ultimate:ultimate@localhost:5432/ultimate_vision"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"

    detector_weights: str = "weights/ultrack_v1.pt"  # entrenado con las marcas de Simón: scripts/entrenar_detector.py
    pose_weights: str = "weights/yolo26s-pose.pt"
    infer_width: int = 1280
    batch_size: int = 4
    flush_every_frames: int = 300
    device: str = "cuda:0"

    def weights_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else WORKER_ROOT / p


settings = Settings()
