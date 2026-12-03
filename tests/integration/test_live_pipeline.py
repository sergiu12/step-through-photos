"""Live Vertex AI end-to-end QA test using all 4 realistic QA photos of Daniel.

Runs the full Google ADK SequentialAgent pipeline:
  Gemini 4 Argon (Subject Analyzer)
  -> Gemini 4 Neon (Transition Director)
  -> Nano Banana 2.1 / Pro (Frame Prep)
  -> Omni 1.2 Flash (3 parallel first->last frame clips)
  -> Gemini 4 Argon (Visual QA Critic)
  -> FFmpeg (Seamless stitched MP4)
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from backend.jobs import JobManager
from step_through_agent.agent import run_pipeline_for_project
from step_through_agent.schemas import GenerationConfig, SubjectPin
from step_through_agent.tools.storage import LocalStorage
from step_through_agent.tools.video_stitcher import probe_video


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_four_photo_parallel_video_generation(tmp_path: Path, qa_photos):
    storage = LocalStorage(tmp_path)
    manager = JobManager(storage=storage)

    project = manager.create_project(
        GenerationConfig(
            subject_name="Daniel",
            aspect_ratio="16:9",
            clip_duration_sec=4,
            nano_banana_mode="auto",
            style_prompt="Warm candid 35mm documentary style, natural movement and smooth camera transitions.",
            enable_visual_qa=True,
        )
    )

    pins: dict[str, SubjectPin | None] = {}
    for item in qa_photos:
        photo = manager.add_photo(project.id, item.filename, item.path.read_bytes())
        pins[photo.id] = SubjectPin(x=item.pin_x, y=item.pin_y)

    project = manager.update_photos(project.id, pins=pins)

    events: list[str] = []

    async def _log_progress(_state, message: str) -> None:
        events.append(message)
        print(f"[QA LIVE] {message}")

    t0 = time.monotonic()
    result = await run_pipeline_for_project(
        project,
        storage=storage,
        on_progress=_log_progress,
    )
    elapsed = time.monotonic() - t0
    print(f"[QA LIVE] Full 4-photo (3 parallel pairs) pipeline finished in {elapsed:.1f}s")

    assert result.status == "completed", f"Pipeline failed: {result.error}"
    assert result.subject_profile is not None
    assert len(result.pairs) == 3
    assert all(p.status == "ready" for p in result.pairs)
    assert all(p.clip_storage_key is not None for p in result.pairs)
    assert result.final_video_key is not None

    final_path = storage.materialize_to_path(result.final_video_key, tmp_path / "verify")
    probe = probe_video(final_path)
    assert probe.has_video is True
    assert probe.has_audio is True
    assert probe.width == 1280
    assert probe.height == 720
    assert probe.duration_sec >= 8.0
    print(
        f"[QA LIVE] Verified final.mp4: {probe.duration_sec:.2f}s, "
        f"{probe.width}x{probe.height}, v={probe.video_codec}, a={probe.audio_codec}"
    )
