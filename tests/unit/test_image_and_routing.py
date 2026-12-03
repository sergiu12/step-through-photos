"""Unit tests for image normalization, crosshair pin rendering, and Nano Banana routing."""

from __future__ import annotations

import io

from PIL import Image

from step_through_agent.schemas import SubjectPin
from step_through_agent.tools.image_prep import (
    aspect_ratio_delta,
    draw_pin_overlay,
    normalize_uploaded_photo,
    resolve_nano_banana_model_id,
    select_nano_banana_tier,
)


def test_normalize_uploaded_photo_and_pin_overlay(qa_photos):
    raw = qa_photos[0].path.read_bytes()
    norm_bytes, w, h = normalize_uploaded_photo(raw)
    assert w > 0 and h > 0
    assert max(w, h) <= 2048

    pin = SubjectPin(x=qa_photos[0].pin_x, y=qa_photos[0].pin_y)
    annotated = draw_pin_overlay(norm_bytes, pin)
    assert annotated != norm_bytes
    with Image.open(io.BytesIO(annotated)) as img:
        assert img.size == (w, h)


def test_nano_banana_routing_exact_match_preserves_original():
    tier, _ = select_nano_banana_tier(
        width=1920, height=1080, target_aspect="16:9", mode="auto"
    )
    assert tier == "none"
    assert resolve_nano_banana_model_id(tier) is None


def test_nano_banana_routing_default_2_1_for_moderate_aspect_change():
    # 4:3 -> 16:9 has ~25% delta; test a ~15% shift (e.g. 3:2 -> 16:9 = 15.6%)
    delta = aspect_ratio_delta(1500, 1000, "16:9")
    assert 0.06 < delta < 0.25
    tier, _ = select_nano_banana_tier(
        width=1500, height=1000, target_aspect="16:9", mode="auto", crowded_or_occluded=False
    )
    assert tier == "nano_banana_2_1"
    assert resolve_nano_banana_model_id(tier) == "gemini-nano-banana-2.1"


def test_nano_banana_routing_escalates_to_pro_on_complex_or_large_shift():
    # Crowded/occluded subject escalates to Nano Banana Pro
    tier_crowded, _ = select_nano_banana_tier(
        width=1500, height=1000, target_aspect="16:9", mode="auto", crowded_or_occluded=True
    )
    assert tier_crowded == "nano_banana_pro"
    assert resolve_nano_banana_model_id(tier_crowded) == "gemini-3-pro-image"

    # Portrait 9:16 photo into 16:9 landscape (>25% shift) escalates to Pro
    tier_large, _ = select_nano_banana_tier(
        width=1080, height=1920, target_aspect="16:9", mode="auto", crowded_or_occluded=False
    )
    assert tier_large == "nano_banana_pro"

    # Explicit user 'pro' mode always uses Pro when framing is needed
    tier_forced, _ = select_nano_banana_tier(
        width=1500, height=1000, target_aspect="16:9", mode="pro", crowded_or_occluded=False
    )
    assert tier_forced == "nano_banana_pro"
