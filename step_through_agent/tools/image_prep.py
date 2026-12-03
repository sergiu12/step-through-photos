"""Image preparation, EXIF normalization, pin annotation, and Nano Banana 2.1 / Pro framing."""

from __future__ import annotations

import base64
import io
import logging

from PIL import Image, ImageDraw, ImageOps

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import (
    AspectRatio,
    NanoBananaMode,
    NanoBananaTier,
    SubjectPin,
)
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry

logger = logging.getLogger(__name__)

ASPECT_RATIO_FLOAT: dict[AspectRatio, float] = {
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
}

TARGET_DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}


def normalize_uploaded_photo(raw_bytes: bytes) -> tuple[bytes, int, int]:
    """Fix EXIF orientation, convert to RGB PNG/JPEG bytes, and return (bytes, width, height)."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        # Cap huge uploads at 2048px long edge to keep API latency snappy while preserving detail
        max_edge = 2048
        if max(img.width, img.height) > max_edge:
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), img.width, img.height


def draw_pin_overlay(image_bytes: bytes, pin: SubjectPin) -> bytes:
    """Draw a high-contrast crosshair over the user's (x, y) pin for Gemini 4 vision grounding."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        annotated = img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    cx = int(round(pin.x * w))
    cy = int(round(pin.y * h))
    radius = max(18, int(min(w, h) * 0.035))
    line_len = int(radius * 1.7)
    stroke = max(4, radius // 6)

    # White outer ring + bright magenta inner ring so it stands out on any lighting
    draw.ellipse(
        (cx - radius - stroke, cy - radius - stroke, cx + radius + stroke, cy + radius + stroke),
        outline=(255, 255, 255),
        width=stroke + 2,
    )
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        outline=(255, 0, 170),
        width=stroke,
    )
    draw.line((cx - line_len, cy, cx + line_len, cy), fill=(255, 0, 170), width=stroke)
    draw.line((cx, cy - line_len, cx, cy + line_len), fill=(255, 0, 170), width=stroke)

    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def aspect_ratio_delta(width: int, height: int, target_aspect: AspectRatio) -> float:
    """Return fractional difference between the photo's aspect ratio and target aspect ratio."""
    if height <= 0:
        return 1.0
    actual = width / height
    target = ASPECT_RATIO_FLOAT[target_aspect]
    return abs(actual - target) / target


def select_nano_banana_tier(
    *,
    width: int,
    height: int,
    target_aspect: AspectRatio,
    mode: NanoBananaMode,
    crowded_or_occluded: bool = False,
    tolerance: float = 0.06,
) -> tuple[NanoBananaTier, str]:
    """Deterministic helper for selecting Nano Banana 2.1 vs Nano Banana Pro vs none."""
    delta = aspect_ratio_delta(width, height, target_aspect)
    if delta <= tolerance:
        return "none", f"Matches {target_aspect} within {delta:.1%} tolerance; preserving original pixels."
    if mode == "pro":
        return "nano_banana_pro", f"User selected Nano Banana Pro mode (aspect delta {delta:.1%})."
    if crowded_or_occluded or delta > 0.25:
        reason_parts = []
        if crowded_or_occluded:
            reason_parts.append("crowded/occluded subject")
        if delta > 0.25:
            reason_parts.append(f"large aspect ratio shift ({delta:.1%})")
        return (
            "nano_banana_pro",
            f"Escalated to Nano Banana Pro due to {' and '.join(reason_parts)}.",
        )
    return (
        "nano_banana_2_1",
        f"Using default Nano Banana 2.1 for clean {target_aspect} framing (aspect delta {delta:.1%}).",
    )


def resolve_nano_banana_model_id(tier: NanoBananaTier, settings: Settings | None = None) -> str | None:
    """Map a NanoBananaTier to the configured Vertex AI / Gemini model ID."""
    cfg = settings or get_settings()
    if tier == "nano_banana_2_1":
        return cfg.nano_banana_default_model
    if tier == "nano_banana_pro":
        return cfg.nano_banana_pro_model
    return None


def _extract_image_bytes_from_interaction(interaction: object) -> bytes | None:
    """Extract raw image bytes from a google-genai Interactions API response."""
    output_image = getattr(interaction, "output_image", None)
    if output_image and getattr(output_image, "data", None):
        data = output_image.data
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)

    for attr in ("outputs", "steps"):
        items = getattr(interaction, attr, None) or []
        for item in items:
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                data = item.data
                return base64.b64decode(data) if isinstance(data, str) else bytes(data)
            content = getattr(item, "content", None) or []
            for block in content:
                if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                    data = block.data
                    return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    return None


def _fallback_letterbox_or_crop(image_bytes: bytes, target_aspect: AspectRatio) -> bytes:
    """Safe Pillow fallback if image model returns no image bytes."""
    target_w, target_h = TARGET_DIMENSIONS[target_aspect]
    with Image.open(io.BytesIO(image_bytes)) as img:
        fitted = ImageOps.fit(img.convert("RGB"), (target_w, target_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        fitted.save(buf, format="JPEG", quality=94)
        return buf.getvalue()


async def prepare_frame_with_nano_banana(
    *,
    image_bytes: bytes,
    target_aspect: AspectRatio,
    tier: NanoBananaTier,
    outpaint_prompt: str,
    settings: Settings | None = None,
) -> tuple[bytes, str | None]:
    """Prepare a keyframe to exact `target_aspect` using Nano Banana 2.1 or Pro.

    Returns (prepared_image_bytes, model_id_used_or_none).
    """
    if tier == "none":
        return image_bytes, None

    cfg = settings or get_settings()
    model_id = resolve_nano_banana_model_id(tier, cfg)
    assert model_id is not None

    client = create_genai_client(cfg)
    img_b64 = base64.b64encode(image_bytes).decode("utf-8")
    prompt = outpaint_prompt.strip() or (
        f"Naturally extend and reframe this exact photograph to a {target_aspect} aspect ratio. "
        "Keep every person's face, expression, clothing, pose, and foreground details completely "
        "identical to the original photograph; only extend the surrounding scene seamlessly."
    )

    def _call() -> object:
        kwargs: dict[str, object] = {
            "model": model_id,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": img_b64, "mime_type": "image/jpeg"},
            ],
            "response_format": {
                "type": "image",
                "aspect_ratio": target_aspect,
            },
        }
        if tier == "nano_banana_pro":
            kwargs["generation_config"] = {"thinking_level": "high"}
        return client.interactions.create(**kwargs)

    try:
        interaction = await run_with_retry(_call, attempts=3, label=f"nano_banana({model_id})")
        out_bytes = _extract_image_bytes_from_interaction(interaction)
        if out_bytes:
            # Normalize output to crisp RGB JPEG
            with Image.open(io.BytesIO(out_bytes)) as out_img:
                buf = io.BytesIO()
                out_img.convert("RGB").save(buf, format="JPEG", quality=94)
                return buf.getvalue(), model_id
        logger.warning("Nano Banana (%s) returned no image bytes; using Pillow fallback.", model_id)
    except Exception as exc:
        logger.warning("Nano Banana (%s) failed (%s); using Pillow fallback.", model_id, exc)

    return _fallback_letterbox_or_crop(image_bytes, target_aspect), f"{model_id}:fallback"
