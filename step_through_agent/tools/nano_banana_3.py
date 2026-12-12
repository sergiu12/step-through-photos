"""Nano Banana 3 (`gemini-nano-banana-3`) keyframe generation & clean-plate QA tools.

Implements the recipes documented in `.agents/skills/nano-banana-3/SKILL.md`:
  1. Clean-plate person + held-prop removal (empty chair/spot, frozen bystanders)
  2. Automated Gemini 4 Neon clean-plate self-audit with 1x targeted retry
  3. Staging/bridge keyframe generation with `thinking_level="high"`
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
from typing import Any

from google.genai import types
from PIL import Image

from step_through_agent.config import Settings, get_settings
from step_through_agent.prompts import BRIDGE_KEYFRAME_QA_PROMPT, CLEAN_PLATE_QA_PROMPT
from step_through_agent.schemas import (
    AspectRatio,
    BridgeKeyframeQAResult,
    CleanPlateQAResult,
    SubjectPin,
)
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.image_prep import (
    _extract_image_bytes_from_interaction,
    draw_pin_overlay,
)
from step_through_agent.tools.video_gen import is_safety_filter_error, rephrase_prompt_for_safety

logger = logging.getLogger(__name__)


async def _audit_clean_plate_with_gemini4(
    *,
    original_image_bytes: bytes,
    clean_plate_bytes: bytes,
    held_props: list[str],
    settings: Settings,
) -> CleanPlateQAResult:
    """Verify with Gemini 4 Neon that the subject & held props are removed and bystanders preserved."""
    client = create_genai_client(settings)
    props_desc = ", ".join(held_props) if held_props else "(none specified)"
    parts: list[types.Part] = [
        types.Part(
            text=(
                f"Target person's held props that should also be removed: {props_desc}. "
                "Compare image 1 (Original) and image 2 (Clean Plate)."
            )
        ),
        types.Part(text="1. Original photograph:"),
        types.Part.from_bytes(data=original_image_bytes, mime_type="image/jpeg"),
        types.Part(text="2. Generated Clean Plate:"),
        types.Part.from_bytes(data=clean_plate_bytes, mime_type="image/jpeg"),
    ]

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.reasoning_model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=CLEAN_PLATE_QA_PROMPT,
                response_mime_type="application/json",
                response_schema=CleanPlateQAResult,
                temperature=0.1,
            ),
        )

    resp = await run_with_retry(_call, attempts=2, label="gemini4_clean_plate_qa")
    return CleanPlateQAResult.model_validate_json(resp.text)


async def generate_clean_plate_nb3(
    *,
    original_image_bytes: bytes,
    pin: SubjectPin | None,
    edit_prompt: str,
    held_props: list[str] | None = None,
    aspect_ratio: AspectRatio = "16:9",
    image_size: str = "2K",
    enable_qa: bool = True,
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a clean-plate photo with ONLY the pinned person & their held props removed.

    Passes [original_image, crosshair_reference_image] to `gemini-nano-banana-3` with
    `thinking_level="high"`, then optionally audits the clean plate with Gemini 4 Neon
    and performs 1 targeted retry if any subject/prop residue or bystander drift is detected.
    """
    cfg = settings or get_settings()
    model_id = cfg.nano_banana_3_model
    client = create_genai_client(cfg)
    props = held_props or []
    props_clause = (
        f"Also completely remove these hand-held/carried items belonging to the removed person so no "
        f"floating or duplicate props remain: {', '.join(props)}. "
        if props
        else "Also remove any hand-held object (glass, bag, keys, paper) held exclusively by the removed person. "
    )

    orig_b64 = base64.b64encode(original_image_bytes).decode("utf-8")
    ref_b64 = (
        base64.b64encode(draw_pin_overlay(original_image_bytes, pin)).decode("utf-8")
        if pin is not None
        else None
    )

    async def _render(extra_fix: str = "") -> bytes:
        text_prompt = (
            "Edit the FIRST photograph to create a photorealistic clean plate with ONLY the "
            "target person completely removed. "
            + (
                "The SECOND image has a magenta crosshair indicating WHICH person to remove — "
                "NEVER draw any crosshair or marker in the output. "
                if ref_b64
                else ""
            )
            + f"{edit_prompt} {props_clause}"
            + (f"CRITICAL FIX: {extra_fix} " if extra_fix else "")
            + "Keep EVERY OTHER person, their exact pose, expression, clothing, bystander props, "
            "background architecture, camera framing, and lighting 100% pixel-identical to the "
            "first photograph. Reconstruct only the vacated space (empty chair, floor, wall, "
            "scenery, and natural shadows) behind the removed person."
        )
        input_parts: list[dict[str, str]] = [
            {"type": "text", "text": text_prompt},
            {"type": "image", "data": orig_b64, "mime_type": "image/jpeg"},
        ]
        if ref_b64:
            input_parts.append({"type": "image", "data": ref_b64, "mime_type": "image/jpeg"})

        max_safety = max(0, cfg.max_safety_retries)
        active_prompt = text_prompt
        raw_out: bytes | None = None
        for safety_attempt in range(max_safety + 1):
            parts_for_attempt = [
                {"type": "text", "text": active_prompt},
                *input_parts[1:],
            ]

            def _call(p: list[dict[str, str]] = parts_for_attempt) -> object:
                return client.interactions.create(
                    model=model_id,
                    input=p,
                    generation_config={"thinking_level": "high"},
                    response_format={
                        "type": "image",
                        "aspect_ratio": aspect_ratio,
                        "image_size": image_size,
                    },
                )

            try:
                interaction = await asyncio.to_thread(_call)
            except Exception as exc:
                if is_safety_filter_error(exc) and safety_attempt < max_safety:
                    next_retry = safety_attempt + 1
                    logger.warning(
                        "Nano Banana 3 hit safety filter (retry %d/%d); rephrasing neutrally.",
                        next_retry,
                        max_safety,
                    )
                    active_prompt = await rephrase_prompt_for_safety(
                        active_prompt, retry_number=next_retry, settings=cfg
                    )
                    await asyncio.sleep(1.0)
                    continue
                if is_safety_filter_error(exc):
                    raise
                interaction = await run_with_retry(
                    _call, attempts=2, label=f"nb3_clean_plate({model_id})"
                )

            raw_out = _extract_image_bytes_from_interaction(interaction)
            if raw_out:
                break
            if safety_attempt < max_safety:
                active_prompt = await rephrase_prompt_for_safety(
                    active_prompt, retry_number=safety_attempt + 1, settings=cfg
                )
                await asyncio.sleep(1.0)

        if not raw_out:
            raise RuntimeError(f"Nano Banana 3 ({model_id}) returned no image bytes for clean plate.")
        with Image.open(io.BytesIO(raw_out)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=94)
            return buf.getvalue()

    best_bytes = await _render()

    if enable_qa:
        try:
            qa = await _audit_clean_plate_with_gemini4(
                original_image_bytes=original_image_bytes,
                clean_plate_bytes=best_bytes,
                held_props=props,
                settings=cfg,
            )
            if not qa.passed and qa.fix_instruction:
                logger.info(
                    "Clean plate QA flagged %s; regenerating with fix: %s",
                    qa.issues,
                    qa.fix_instruction,
                )
                best_bytes = await _render(extra_fix=qa.fix_instruction)
        except Exception as exc:
            logger.warning("Clean plate QA check skipped due to error: %s", exc)

    return best_bytes, model_id


async def generate_staging_keyframe_nb3(
    *,
    original_image_bytes: bytes,
    pin: SubjectPin | None,
    edit_prompt: str,
    held_props: list[str] | None = None,
    subject_scale_fraction: float = 0.5,
    next_photo_bytes: bytes | None = None,
    aspect_ratio: AspectRatio = "16:9",
    image_size: str = "2K",
    enable_qa: bool = True,
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a match-cut obstacle-clearance staging keyframe with Nano Banana 3 + QA audit.

    Repositions ONLY the pinned target person laterally around a table/obstacle into a clear
    open aisle at the EXACT same subject scale (`subject_scale_fraction`, match-cut framing)
    while reconstructing their vacated seat cleanly and keeping all bystanders 100% frozen.
    """
    cfg = settings or get_settings()
    model_id = cfg.nano_banana_3_model
    client = create_genai_client(cfg)
    props = held_props or []
    props_clause = (
        f"Their previously held items ({', '.join(props)}) are naturally carried with them or set aside cleanly so the vacated seat is clear. "
        if props
        else ""
    )
    scale_pct = max(20, min(90, int(round(subject_scale_fraction * 100))))

    orig_b64 = base64.b64encode(original_image_bytes).decode("utf-8")
    image_parts: list[dict[str, str]] = [
        {"type": "image", "data": orig_b64, "mime_type": "image/jpeg"}
    ]
    if pin is not None:
        ref_bytes = draw_pin_overlay(original_image_bytes, pin)
        image_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(ref_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )
    if next_photo_bytes is not None:
        image_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(next_photo_bytes).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )

    async def _render(extra_fix: str = "") -> bytes:
        base_prompt = (
            "Edit the FIRST photograph into a photorealistic match-cut staging frame where ONLY "
            "the single target person has risen from their seat and stepped cleanly into the open "
            "walkable aisle beside the table/obstacle, while their original chair or seat is "
            "cleanly reconstructed as empty and unoccupied. "
            f"Keep the target person at a matching camera scale (roughly {scale_pct}% of frame height) "
            "facing naturally forward in mid-stride along the open aisle. "
            + (
                "The SECOND image contains a magenta crosshair solely to identify the target person; "
                "render a clean, natural photograph completely free of any markers or overlays. "
                if pin
                else ""
            )
            + f"{edit_prompt} {props_clause}"
            + (f"IMPORTANT REFINEMENT: {extra_fix} " if extra_fix else "")
            + "Keep every other person in the scene completely frozen in their exact original pose, "
            "expression, and wardrobe, matching the original photograph's lighting, color grade, and "
            "photorealism. Depict exactly one instance of the target person with their exact facial "
            "identity and outfit preserved."
        )

        max_safety = max(0, cfg.max_safety_retries)
        active_prompt = base_prompt
        out_bytes: bytes | None = None

        for safety_attempt in range(max_safety + 1):
            parts_for_attempt = [{"type": "text", "text": active_prompt}, *image_parts]

            def _call(p: list[dict[str, str]] = parts_for_attempt) -> object:
                return client.interactions.create(
                    model=model_id,
                    input=p,
                    generation_config={"thinking_level": "high"},
                    response_format={
                        "type": "image",
                        "aspect_ratio": aspect_ratio,
                        "image_size": image_size,
                    },
                )

            try:
                interaction = await asyncio.to_thread(_call)
            except Exception as exc:
                if is_safety_filter_error(exc) and safety_attempt < max_safety:
                    next_retry = safety_attempt + 1
                    logger.warning(
                        "Nano Banana 3 staging hit safety filter (retry %d/%d); rephrasing neutrally.",
                        next_retry,
                        max_safety,
                    )
                    active_prompt = await rephrase_prompt_for_safety(
                        active_prompt, retry_number=next_retry, settings=cfg
                    )
                    await asyncio.sleep(1.0)
                    continue
                if is_safety_filter_error(exc):
                    raise
                interaction = await run_with_retry(
                    _call, attempts=2, label=f"nb3_staging({model_id})"
                )

            out_bytes = _extract_image_bytes_from_interaction(interaction)
            if out_bytes:
                break
            if safety_attempt < max_safety:
                active_prompt = await rephrase_prompt_for_safety(
                    active_prompt, retry_number=safety_attempt + 1, settings=cfg
                )
                await asyncio.sleep(1.0)

        if not out_bytes:
            raise RuntimeError(
                f"Nano Banana 3 ({model_id}) returned no image bytes for staging frame."
            )

        with Image.open(io.BytesIO(out_bytes)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=94)
            return buf.getvalue()

    best_bytes = await _render()

    if enable_qa:
        try:
            qa = await _audit_clean_plate_with_gemini4(
                original_image_bytes=original_image_bytes,
                clean_plate_bytes=best_bytes,
                held_props=props,
                settings=cfg,
            )
            if not qa.passed and qa.fix_instruction:
                logger.info(
                    "Staging keyframe QA flagged %s; regenerating with fix: %s",
                    qa.issues,
                    qa.fix_instruction,
                )
                best_bytes = await _render(extra_fix=qa.fix_instruction)
        except Exception as exc:
            logger.warning("Staging keyframe QA check skipped due to error: %s", exc)

    return best_bytes, model_id


async def _audit_bridge_keyframe_with_gemini4(
    *,
    origin_image_bytes: bytes,
    target_image_bytes: bytes,
    bridge_bytes: bytes,
    settings: Settings,
) -> BridgeKeyframeQAResult:
    """Verify with Gemini 4 Neon that the bridge shows Origin S_i walking forward inside Target E_{i+1}."""
    client = create_genai_client(settings)
    parts: list[types.Part] = [
        types.Part(
            text=(
                "Audit image 3 (Generated Bridge Keyframe) against image 1 (Origin photo P_i) "
                "and image 2 (Target photo P_{i+1})."
            )
        ),
        types.Part(text="1. ORIGIN photograph (P_i — subject's required origin outfit & look):"),
        types.Part.from_bytes(data=origin_image_bytes, mime_type="image/jpeg"),
        types.Part(text="2. TARGET photograph (P_{i+1} — required target environment & bystanders):"),
        types.Part.from_bytes(data=target_image_bytes, mime_type="image/jpeg"),
        types.Part(text="3. GENERATED BRIDGE KEYFRAME (bridge_i):"),
        types.Part.from_bytes(data=bridge_bytes, mime_type="image/jpeg"),
    ]

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.reasoning_model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=BRIDGE_KEYFRAME_QA_PROMPT,
                response_mime_type="application/json",
                response_schema=BridgeKeyframeQAResult,
                temperature=0.1,
            ),
        )

    resp = await run_with_retry(_call, attempts=2, label="gemini4_bridge_keyframe_qa")
    return BridgeKeyframeQAResult.model_validate_json(resp.text)


async def generate_bridge_keyframe_nb3(
    *,
    origin_image_bytes: bytes,
    origin_pin: SubjectPin | None,
    target_image_bytes: bytes,
    target_pin: SubjectPin | None,
    edit_prompt: str,
    target_held_props: list[str] | None = None,
    aspect_ratio: AspectRatio = "16:9",
    image_size: str = "2K",
    enable_qa: bool = True,
    settings: Settings | None = None,
) -> tuple[bytes, str]:
    """Generate a Nano Banana 3 'Origin Subject in Target Environment' bridge keyframe + QA audit.

    Places the exact ORIGIN subject (wearing P_i's exact clothing, hair, beard, and accessories)
    striding naturally FORWARD along an open walkway inside the TARGET environment (P_{i+1}),
    while reconstructing P_{i+1}'s destination seat/spot as cleanly empty and keeping every
    bystander in P_{i+1} completely frozen. Includes max-6 safety retries and Gemini 4 Neon QA.
    """
    cfg = settings or get_settings()
    model_id = cfg.nano_banana_3_model
    client = create_genai_client(cfg)
    props = target_held_props or []
    props_clause = (
        f"Reconstruct the vacated destination spot in the first photo cleanly with these target-photo "
        f"items cleared ({', '.join(props)}). "
        if props
        else ""
    )

    target_b64 = base64.b64encode(target_image_bytes).decode("utf-8")
    origin_b64 = base64.b64encode(origin_image_bytes).decode("utf-8")
    target_ref_b64 = (
        base64.b64encode(draw_pin_overlay(target_image_bytes, target_pin)).decode("utf-8")
        if target_pin is not None
        else None
    )
    origin_ref_b64 = (
        base64.b64encode(draw_pin_overlay(origin_image_bytes, origin_pin)).decode("utf-8")
        if origin_pin is not None
        else None
    )

    image_parts: list[dict[str, str]] = [
        {"type": "image", "data": target_b64, "mime_type": "image/jpeg"},
        {"type": "image", "data": origin_b64, "mime_type": "image/jpeg"},
    ]
    if target_ref_b64:
        image_parts.append({"type": "image", "data": target_ref_b64, "mime_type": "image/jpeg"})
    if origin_ref_b64:
        image_parts.append({"type": "image", "data": origin_ref_b64, "mime_type": "image/jpeg"})

    async def _render(extra_fix: str = "") -> bytes:
        text_prompt = (
            "Create a photorealistic cinematic bridge photograph set inside the FIRST photograph's "
            "exact environment, lighting, camera composition, and frozen bystanders, with the target "
            "person's final seat or standing spot cleanly reconstructed as empty and unoccupied. "
            "Place the exact person from the SECOND photograph — wearing the SECOND photograph's "
            "exact clothing, hairstyle, facial hair, and accessories completely unchanged — striding "
            "naturally FORWARD along an open walkable aisle or foreground path toward that empty "
            "destination spot. "
            "Any additional reference images contain magenta crosshairs solely to identify the subject "
            "in each photo; render a clean, natural photograph completely free of any markers or overlays. "
            f"{edit_prompt} {props_clause}"
            + (f"IMPORTANT REFINEMENT: {extra_fix} " if extra_fix else "")
            + "Depict exactly ONE instance of the target person, naturally lit to match the first "
            "photograph's environment, facing forward in natural mid-stride toward their destination "
            "while every other person from the first photograph remains completely frozen in their "
            "exact original pose and wardrobe."
        )

        max_safety = max(0, cfg.max_safety_retries)
        active_prompt = text_prompt
        raw_out: bytes | None = None

        for safety_attempt in range(max_safety + 1):
            parts_for_attempt = [{"type": "text", "text": active_prompt}, *image_parts]

            def _call(p: list[dict[str, str]] = parts_for_attempt) -> object:
                return client.interactions.create(
                    model=model_id,
                    input=p,
                    generation_config={"thinking_level": "high"},
                    response_format={
                        "type": "image",
                        "aspect_ratio": aspect_ratio,
                        "image_size": image_size,
                    },
                )

            try:
                interaction = await asyncio.to_thread(_call)
            except Exception as exc:
                if is_safety_filter_error(exc) and safety_attempt < max_safety:
                    next_retry = safety_attempt + 1
                    logger.warning(
                        "Nano Banana 3 bridge hit safety filter (retry %d/%d); rephrasing neutrally.",
                        next_retry,
                        max_safety,
                    )
                    active_prompt = await rephrase_prompt_for_safety(
                        active_prompt, retry_number=next_retry, settings=cfg
                    )
                    await asyncio.sleep(1.0)
                    continue
                if is_safety_filter_error(exc):
                    raise
                interaction = await run_with_retry(
                    _call, attempts=2, label=f"nb3_bridge({model_id})"
                )

            raw_out = _extract_image_bytes_from_interaction(interaction)
            if raw_out:
                break
            if safety_attempt < max_safety:
                active_prompt = await rephrase_prompt_for_safety(
                    active_prompt, retry_number=safety_attempt + 1, settings=cfg
                )
                await asyncio.sleep(1.0)

        if not raw_out:
            raise RuntimeError(f"Nano Banana 3 ({model_id}) returned no image bytes for bridge frame.")
        with Image.open(io.BytesIO(raw_out)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=94)
            return buf.getvalue()

    best_bytes = await _render()

    if enable_qa:
        try:
            qa = await _audit_bridge_keyframe_with_gemini4(
                origin_image_bytes=origin_image_bytes,
                target_image_bytes=target_image_bytes,
                bridge_bytes=best_bytes,
                settings=cfg,
            )
            if not qa.passed and qa.fix_instruction:
                logger.info(
                    "Bridge keyframe QA flagged %s; regenerating with fix: %s",
                    qa.issues,
                    qa.fix_instruction,
                )
                best_bytes = await _render(extra_fix=qa.fix_instruction)
        except Exception as exc:
            logger.warning("Bridge keyframe QA check skipped due to error: %s", exc)

    return best_bytes, model_id
