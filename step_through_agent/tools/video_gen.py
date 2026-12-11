"""Gemini Omni 1.2 Flash first-frame to last-frame video generation via Interactions API.

Includes an automatic safety-filter recovery loop (up to `max_safety_retries=6` retries)
that neutrally rephrases prompts whenever a false-positive Responsible AI / safety block occurs.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import AspectRatio
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry

logger = logging.getLogger(__name__)

SafetyRetryCallback = Callable[[int, int, str], Awaitable[None]]

_SAFETY_KEYWORDS = (
    "'code': 'safety'",
    '"code": "safety"',
    "responsible ai",
    "minor safety",
    "try rephrasing the prompt",
    "violates google",
    "safety filter",
    "content policy",
)

_FALLBACK_SAFE_PROMPTS = (
    "A calm, wholesome cinematic memory transition. The main person moves gently and naturally "
    "from the starting photograph to the ending photograph with smooth, steady camera framing "
    "and soft ambient environmental sound.",
    "A serene, family-friendly documentary transition between two everyday photographs. "
    "Keep the framing respectful, natural, and well-lit as the main subject smoothly steps "
    "from the first scene into the second scene.",
    "Smooth, natural photographic motion bridging the first image and the second image. "
    "Gentle lighting continuity, calm everyday movement, and peaceful ambient audio.",
)


def is_safety_filter_error(exc: Exception) -> bool:
    """Return True if `exc` indicates a Vertex AI / Gemini Responsible AI safety block."""
    msg = str(exc).lower()
    return any(kw in msg for kw in _SAFETY_KEYWORDS)


async def rephrase_prompt_for_safety(
    original_prompt: str,
    *,
    retry_number: int,
    settings: Settings,
) -> str:
    """Rephrase a video/image prompt into calm, neutral, family-safe phrasing using Gemini 4."""
    # On later retries, progressively simplify toward clean fallback phrasing
    if retry_number >= 4:
        return _FALLBACK_SAFE_PROMPTS[(retry_number - 4) % len(_FALLBACK_SAFE_PROMPTS)]

    client = create_genai_client(settings)
    rewrite_instruction = (
        "Rewrite the following cinematic video transition prompt so it is 100% wholesome, "
        "neutral, objective, and family-friendly, avoiding any potentially sensitive words "
        "(avoid mentioning age, youth, alcohol/wine/drinks, physical contact, or dramatic terms). "
        "Keep it to 2-3 concise sentences describing calm, natural movement from the first image "
        "to the second image. Return ONLY the rewritten prompt text.\n\n"
        f"Attempt #{retry_number} — Original prompt:\n{original_prompt}"
    )

    def _call() -> str:
        resp = client.models.generate_content(
            model=settings.director_model,
            contents=rewrite_instruction,
        )
        return (resp.text or "").strip()

    try:
        rewritten = await asyncio.to_thread(_call)
        if rewritten and len(rewritten) > 20:
            return rewritten
    except Exception as exc:
        logger.warning("Safety prompt rephrase via %s failed (%s); using fallback.", settings.director_model, exc)

    return _FALLBACK_SAFE_PROMPTS[(retry_number - 1) % len(_FALLBACK_SAFE_PROMPTS)]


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
    on_safety_retry: SafetyRetryCallback | None = None,
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a transition video starting at origin_image and ending at target_image.

    Automatically retries up to `settings.max_safety_retries` (default 6) times with
    neutrally rephrased prompts when a Responsible AI / safety block (400 safety) occurs.
    """
    cfg = settings or get_settings()
    model_id = cfg.omni_video_model
    clamped_duration = max(cfg.min_clip_duration_sec, min(cfg.max_clip_duration_sec, duration_sec))

    origin_b64 = base64.b64encode(origin_image_bytes).decode("utf-8")
    target_b64 = base64.b64encode(target_image_bytes).decode("utf-8")
    client = create_genai_client(cfg)

    current_prompt = prompt
    max_retries = max(0, cfg.max_safety_retries)

    for safety_attempt in range(max_retries + 1):
        full_prompt = (
            f"Use the first image as the exact starting frame and the second image as the exact "
            f"final frame. Generate a smooth, cinematic {clamped_duration}-second {aspect_ratio} "
            f"video transition between them with synchronized natural ambient audio. {current_prompt}"
        )

        def _call(p: str = full_prompt) -> object:
            return client.interactions.create(
                model=model_id,
                input=[
                    {"type": "text", "text": p},
                    {"type": "image", "data": origin_b64, "mime_type": "image/jpeg"},
                    {"type": "image", "data": target_b64, "mime_type": "image/jpeg"},
                ],
            )

        try:
            # Don't waste transient retry attempts on deterministic 400 safety errors;
            # handle safety errors directly in the outer rephrase loop.
            interaction = await asyncio.to_thread(_call)
        except Exception as exc:
            if is_safety_filter_error(exc):
                if safety_attempt >= max_retries:
                    logger.error(
                        "Omni 1.2 safety filter persisted after %d retries: %s",
                        max_retries,
                        exc,
                    )
                    raise
                next_retry = safety_attempt + 1
                current_prompt = await rephrase_prompt_for_safety(
                    current_prompt, retry_number=next_retry, settings=cfg
                )
                logger.warning(
                    "Omni 1.2 hit safety filter (retry %d/%d); rephrased prompt and retrying.",
                    next_retry,
                    max_retries,
                )
                if on_safety_retry:
                    await on_safety_retry(next_retry, max_retries, current_prompt)
                await asyncio.sleep(1.5)
                continue

            # Transient network/5xx/429 error -> retry with exponential backoff
            interaction = await run_with_retry(
                _call,
                attempts=2,
                base_delay_sec=3.0,
                label=f"omni_video({model_id})",
            )

        video_bytes = _extract_video_bytes_from_interaction(interaction)
        if not video_bytes:
            if safety_attempt < max_retries:
                next_retry = safety_attempt + 1
                current_prompt = await rephrase_prompt_for_safety(
                    current_prompt, retry_number=next_retry, settings=cfg
                )
                if on_safety_retry:
                    await on_safety_retry(next_retry, max_retries, current_prompt)
                await asyncio.sleep(1.5)
                continue
            raise RuntimeError(
                f"Omni 1.2 ({model_id}) completed without returning video bytes. "
                f"Response summary: {type(interaction).__name__}"
            )

        logger.info("Generated Omni 1.2 clip (%d bytes) with %s", len(video_bytes), model_id)
        return video_bytes, model_id

    raise RuntimeError(f"Omni 1.2 ({model_id}) exhausted {max_retries} safety retries.")
