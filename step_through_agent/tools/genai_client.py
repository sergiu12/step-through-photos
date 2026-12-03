"""Unified Google Gen AI SDK client factory for Vertex AI (global) and Gemini API."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from google import genai

from step_through_agent.config import Settings, get_settings

logger = logging.getLogger(__name__)


def create_genai_client(settings: Settings | None = None) -> genai.Client:
    """Create a configured google.genai.Client.

    Prefers Vertex AI with ADC when `GOOGLE_GENAI_USE_VERTEXAI=TRUE`, falling back
    to `GEMINI_API_KEY` when running outside GCP.
    """
    cfg = settings or get_settings()
    if cfg.use_vertexai:
        return genai.Client(
            vertexai=True,
            project=cfg.gcp_project,
            location=cfg.gcp_location,
        )
    if cfg.gemini_api_key:
        return genai.Client(api_key=cfg.gemini_api_key)
    return genai.Client()


async def run_with_retry[T](
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay_sec: float = 2.0,
    label: str = "genai_call",
) -> T:
    """Run a blocking Gen AI SDK call in a worker thread with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.to_thread(fn)
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                break
            delay = base_delay_sec * (2 ** (attempt - 1))
            logger.warning(
                "%s failed on attempt %d/%d (%s); retrying in %.1fs",
                label,
                attempt,
                attempts,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
