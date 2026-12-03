"""Gemini Omni 1.2 Flash first-frame to last-frame video generation via Interactions API."""

from __future__ import annotations

import base64
import logging

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import AspectRatio
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry

logger = logging.getLogger(__name__)


def _extract_video_bytes_from_interaction(interaction: object) -> bytes | None:
    """Extract raw MP4 video bytes from an Omni 1.2 Interactions API response."""
    output_video = getattr(interaction, "output_video", None)
    if output_video and getattr(output_video, "data", None):
        data = output_video.data
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)

    for attr in ("outputs", "steps"):
        items = getattr(interaction, attr, None) or []
        for item in items:
            item_type = getattr(item, "type", None)
            if item_type == "video" and getattr(item, "data", None):
                data = item.data
                return base64.b64decode(data) if isinstance(data, str) else bytes(data)
            content = getattr(item, "content", None) or []
            for block in content:
                if getattr(block, "type", None) == "video" and getattr(block, "data", None):
                    data = block.data
                    return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    return None


async def generate_pair_clip_omni(
    *,
    origin_image_bytes: bytes,
    target_image_bytes: bytes,
    prompt: str,
    aspect_ratio: AspectRatio = "16:9",
    duration_sec: int = 5,
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a transition video starting at origin_image and ending at target_image.

    Uses `gemini-omni-1.2-flash` via `client.interactions.create(...)`.
    Returns (mp4_bytes, model_id).
    """
    cfg = settings or get_settings()
    model_id = cfg.omni_video_model
    clamped_duration = max(cfg.min_clip_duration_sec, min(cfg.max_clip_duration_sec, duration_sec))

    origin_b64 = base64.b64encode(origin_image_bytes).decode("utf-8")
    target_b64 = base64.b64encode(target_image_bytes).decode("utf-8")

    full_prompt = (
        f"Use the first image as the exact starting frame and the second image as the exact "
        f"final frame. Generate a smooth, cinematic {clamped_duration}-second {aspect_ratio} "
        f"video transition between them with synchronized natural ambient audio. {prompt}"
    )

    client = create_genai_client(cfg)

    def _call() -> object:
        return client.interactions.create(
            model=model_id,
            input=[
                {"type": "text", "text": full_prompt},
                {"type": "image", "data": origin_b64, "mime_type": "image/jpeg"},
                {"type": "image", "data": target_b64, "mime_type": "image/jpeg"},
            ],
        )

    interaction = await run_with_retry(
        _call,
        attempts=3,
        base_delay_sec=3.0,
        label=f"omni_video({model_id})",
    )
    video_bytes = _extract_video_bytes_from_interaction(interaction)
    if not video_bytes:
        raise RuntimeError(
            f"Omni 1.2 ({model_id}) completed without returning video bytes. "
            f"Response summary: {type(interaction).__name__}"
        )
    logger.info("Generated Omni 1.2 clip (%d bytes) with %s", len(video_bytes), model_id)
    return video_bytes, model_id
