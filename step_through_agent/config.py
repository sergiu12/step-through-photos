"""Central configuration for models, Vertex AI / Gemini API auth, and runtime limits."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application & model configuration resolved from environment variables."""

    # Auth / Vertex AI
    use_vertexai: bool = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE").upper() in {
        "1",
        "TRUE",
        "YES",
    }
    gcp_project: str = os.getenv("GOOGLE_CLOUD_PROJECT", "sergiu-demos")
    gcp_location: str = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or None

    # Models — Gemini 4 (reasoning/director), Nano Banana 2.1 / Pro / 3 (image), Omni 1.2 (video)
    director_model: str = os.getenv("GEMINI_DIRECTOR_MODEL", "gemini-4-hydrogen")
    reasoning_model: str = os.getenv("GEMINI_REASONING_MODEL", "gemini-4-neon")
    nano_banana_default_model: str = os.getenv(
        "NANO_BANANA_DEFAULT_MODEL", "gemini-nano-banana-2.1"
    )
    nano_banana_pro_model: str = os.getenv("NANO_BANANA_PRO_MODEL", "gemini-3-pro-image")
    nano_banana_3_model: str = os.getenv("NANO_BANANA_3_MODEL", "gemini-nano-banana-3")
    omni_video_model: str = os.getenv("OMNI_VIDEO_MODEL", "gemini-omni-1.2-flash")

    # Storage
    gcs_bucket: str | None = os.getenv("GCS_BUCKET") or None
    local_data_dir: str = os.getenv("LOCAL_DATA_DIR", "./data")

    # Generation limits
    max_parallel_clips: int = int(os.getenv("MAX_PARALLEL_CLIPS", "4"))
    min_clip_duration_sec: int = 3
    max_clip_duration_sec: int = 10
    default_clip_duration_sec: int = 5
    max_qa_retries: int = int(os.getenv("MAX_QA_RETRIES", "2"))
    max_safety_retries: int = int(os.getenv("MAX_SAFETY_RETRIES", "6"))
    aspect_ratio_tolerance: float = 0.06


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings(
        use_vertexai=os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE").upper()
        in {"1", "TRUE", "YES"},
        gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT", "sergiu-demos"),
        gcp_location=os.getenv("GOOGLE_CLOUD_LOCATION", "global"),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        director_model=os.getenv("GEMINI_DIRECTOR_MODEL", "gemini-4-hydrogen"),
        reasoning_model=os.getenv("GEMINI_REASONING_MODEL", "gemini-4-neon"),
        nano_banana_default_model=os.getenv(
            "NANO_BANANA_DEFAULT_MODEL", "gemini-nano-banana-2.1"
        ),
        nano_banana_pro_model=os.getenv("NANO_BANANA_PRO_MODEL", "gemini-3-pro-image"),
        nano_banana_3_model=os.getenv("NANO_BANANA_3_MODEL", "gemini-nano-banana-3"),
        omni_video_model=os.getenv("OMNI_VIDEO_MODEL", "gemini-omni-1.2-flash"),
        gcs_bucket=os.getenv("GCS_BUCKET") or None,
        local_data_dir=os.getenv("LOCAL_DATA_DIR", "./data"),
        max_parallel_clips=int(os.getenv("MAX_PARALLEL_CLIPS", "4")),
        max_qa_retries=int(os.getenv("MAX_QA_RETRIES", "2")),
        max_safety_retries=int(os.getenv("MAX_SAFETY_RETRIES", "6")),
    )
