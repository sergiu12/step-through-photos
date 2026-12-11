"""Unit tests for the automatic safety-filter rephrase & retry loop (max 6 retries)."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from step_through_agent.config import Settings
from step_through_agent.tools.video_gen import (
    generate_pair_clip_omni,
    is_safety_filter_error,
)

REAL_SAFETY_ERROR = (
    "Error code: 400 - {'error': {'message': \"Unable to show the generated video. "
    "The output contains content that violates Google's Responsible AI practices on "
    "minor safety. Try rephrasing the prompt. If you think this was an error, send "
    "feedback.\", 'code': 'safety'}}"
)


def test_is_safety_filter_error_detects_real_payload():
    assert is_safety_filter_error(RuntimeError(REAL_SAFETY_ERROR)) is True
    assert is_safety_filter_error(RuntimeError("400 Invalid model name")) is False


@pytest.mark.asyncio
async def test_omni_safety_retry_recovers_after_four_blocks():
    call_count = 0
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42"

    def fake_create(**_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 4:
            raise RuntimeError(REAL_SAFETY_ERROR)
        return SimpleNamespace(
            output_video=SimpleNamespace(data=base64.b64encode(fake_mp4).decode("utf-8"))
        )

    fake_client = MagicMock()
    fake_client.interactions.create.side_effect = fake_create

    retry_events: list[tuple[int, int]] = []

    async def on_retry(retry_num: int, max_r: int, _rewritten: str) -> None:
        retry_events.append((retry_num, max_r))

    with (
        patch("step_through_agent.tools.video_gen.create_genai_client", return_value=fake_client),
        patch(
            "step_through_agent.tools.video_gen.rephrase_prompt_for_safety",
            new=AsyncMock(side_effect=lambda p, retry_number, settings: f"Safe rewrite #{retry_number}"),
        ),
        patch("step_through_agent.tools.video_gen.asyncio.sleep", new=AsyncMock()),
    ):
        video_bytes, model = await generate_pair_clip_omni(
            origin_image_bytes=b"img1",
            target_image_bytes=b"img2",
            prompt="Initial prompt",
            on_safety_retry=on_retry,
            settings=Settings(max_safety_retries=6),
        )

    assert video_bytes == fake_mp4
    assert model == "gemini-omni-1.2-flash"
    assert call_count == 5  # 1 initial + 4 retries
    assert retry_events == [(1, 6), (2, 6), (3, 6), (4, 6)]


@pytest.mark.asyncio
async def test_omni_safety_retry_exhausts_at_six_retries():
    fake_client = MagicMock()
    fake_client.interactions.create.side_effect = RuntimeError(REAL_SAFETY_ERROR)

    with (
        patch("step_through_agent.tools.video_gen.create_genai_client", return_value=fake_client),
        patch(
            "step_through_agent.tools.video_gen.rephrase_prompt_for_safety",
            new=AsyncMock(return_value="Neutral safe prompt"),
        ),
        patch("step_through_agent.tools.video_gen.asyncio.sleep", new=AsyncMock()),
        pytest.raises(RuntimeError, match="minor safety"),
    ):
        await generate_pair_clip_omni(
            origin_image_bytes=b"img1",
            target_image_bytes=b"img2",
            prompt="Initial prompt",
            settings=Settings(max_safety_retries=6),
        )

    # 1 initial attempt + 6 safety retries = 7 total calls
    assert fake_client.interactions.create.call_count == 7
