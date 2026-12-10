"""Nano Banana 3 (`gemini-nano-banana-3`) keyframe generation tools.

Implements the recipes documented in `.agents/skills/nano-banana-3/SKILL.md`:
  1. Clean-plate person removal (empty chair / vacated spot, frozen bystanders)
  2. Exit staging keyframes (subject stepping toward frame edge, frozen bystanders)
  3. Aspect-ratio harmonization at 2K with `thinking_level="high"`
"""

from __future__ import annotations

import base64
import io
import logging

from PIL import Image

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import AspectRatio, SubjectPin
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.image_prep import (
    _extract_image_bytes_from_interaction,
    draw_pin_overlay,
)

logger = logging.getLogger(__name__)


async def generate_clean_plate_nb3(
    *,
    original_image_bytes: bytes,
    pin: SubjectPin | None,
    edit_prompt: str,
    aspect_ratio: AspectRatio = "16:9",
    image_size: str = "2K",
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a clean-plate photo with ONLY the pinned person removed using Nano Banana 3.

    Passes [original_image, crosshair_reference_image] so Nano Banana 3 removes ONLY the
    pinned subject while keeping every other person, prop, lighting cue, and camera angle
    identical to the original photograph.
    """
    cfg = settings or get_settings()
    model_id = cfg.nano_banana_3_model
    client = create_genai_client(cfg)

    orig_b64 = base64.b64encode(original_image_bytes).decode("utf-8")
    input_parts: list[dict[str, str]] = [
        {
            "type": "text",
            "text": (
                "Edit the FIRST photograph to create a photorealistic clean plate with ONLY the "
                "target person completely removed. "
                + (
                    "The SECOND image has a magenta crosshair indicating WHICH person to remove — "
                    "NEVER draw any crosshair or marker in the output. "
                    if pin
                    else ""
                )
                + f"{edit_prompt} "
                "Keep EVERY OTHER person, their exact pose, expression, clothing, table items, "
                "background architecture, camera framing, and lighting 100% identical to the "
                "first photograph. Reconstruct only the vacated space (empty chair, floor, wall, "
                "scenery, and natural shadows) behind the removed person."
            ),
        },
        {"type": "image", "data": orig_b64, "mime_type": "image/jpeg"},
    ]
    if pin is not None:
        ref_bytes = draw_pin_overlay(original_image_bytes, pin)
        input_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(ref_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )

    def _call() -> object:
        return client.interactions.create(
            model=model_id,
            input=input_parts,
            generation_config={"thinking_level": "high"},
            response_format={
                "type": "image",
                "aspect_ratio": aspect_ratio,
                "image_size": image_size,
            },
        )

    interaction = await run_with_retry(_call, attempts=3, label=f"nb3_clean_plate({model_id})")
    out_bytes = _extract_image_bytes_from_interaction(interaction)
    if not out_bytes:
        raise RuntimeError(f"Nano Banana 3 ({model_id}) returned no image bytes for clean plate.")

    with Image.open(io.BytesIO(out_bytes)) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=94)
        return buf.getvalue(), model_id


async def generate_staging_keyframe_nb3(
    *,
    original_image_bytes: bytes,
    pin: SubjectPin | None,
    edit_prompt: str,
    next_photo_bytes: bytes | None = None,
    aspect_ratio: AspectRatio = "16:9",
    image_size: str = "2K",
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate an exit/entrance staging keyframe with Nano Banana 3 (`thinking_level="high"`).

    Keeps every bystander and background element frozen identically to Image 1 while
    repositioning ONLY the target person (e.g., stood up from their chair and walking
    toward the edge of the frame to exit into the next scene).
    """
    cfg = settings or get_settings()
    model_id = cfg.nano_banana_3_model
    client = create_genai_client(cfg)

    orig_b64 = base64.b64encode(original_image_bytes).decode("utf-8")
    input_parts: list[dict[str, str]] = [
        {
            "type": "text",
            "text": (
                "Edit the FIRST photograph so that EVERY OTHER person and the entire background "
                "remain 100% frozen and identical to the first photograph, while ONLY the target "
                "person has moved to a new position as described below. "
                + (
                    "The SECOND image has a magenta crosshair identifying the target person — "
                    "NEVER draw any crosshair or marker in the output. "
                    if pin
                    else ""
                )
                + f"{edit_prompt} "
                "Reconstruct the vacated spot/chair naturally behind where they used to be, "
                "preserve their exact facial identity and lighting, and keep all other people "
                "completely unchanged."
            ),
        },
        {"type": "image", "data": orig_b64, "mime_type": "image/jpeg"},
    ]
    if pin is not None:
        ref_bytes = draw_pin_overlay(original_image_bytes, pin)
        input_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(ref_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )
    if next_photo_bytes is not None:
        input_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(next_photo_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )

    def _call() -> object:
        return client.interactions.create(
            model=model_id,
            input=input_parts,
            generation_config={"thinking_level": "high"},
            response_format={
                "type": "image",
                "aspect_ratio": aspect_ratio,
                "image_size": image_size,
            },
        )

    interaction = await run_with_retry(_call, attempts=3, label=f"nb3_staging({model_id})")
    out_bytes = _extract_image_bytes_from_interaction(interaction)
    if not out_bytes:
        raise RuntimeError(f"Nano Banana 3 ({model_id}) returned no image bytes for staging frame.")

    with Image.open(io.BytesIO(out_bytes)) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=94)
        return buf.getvalue(), model_id
