"""Unit & mocked-pipeline tests for pluggable ADK workflows & Frozen World walkthrough."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from google.adk.agents import SequentialAgent

from backend.jobs import JobManager
from backend.server import create_app
from step_through_agent.agent import run_pipeline_for_project
from step_through_agent.schemas import (
    GenerationConfig,
    KeyframeSpec,
    PairPlan,
    PhotoAnalysis,
    PhotoItem,
    StoryboardPlan,
    SubjectPin,
    SubjectProfile,
    WorkflowMetadata,
)
from step_through_agent.tools.storage import LocalStorage
from step_through_agent.tools.video_stitcher import probe_video
from step_through_agent.workflows.base import WorkflowSpec
from step_through_agent.workflows.frozen_world import build_frozen_world_scene_graph
from step_through_agent.workflows.registry import (
    get_workflow,
    list_workflows,
    register_workflow,
)


def _sample_photos(count: int = 4) -> list[PhotoItem]:
    return [
        PhotoItem(
            id=f"p{i}",
            filename=f"photo_{i}.jpg",
            storage_key=f"projects/test/photos/p{i}.jpg",
            width=1280,
            height=720,
            order_index=i,
            pin=SubjectPin(x=0.5, y=0.5),
        )
        for i in range(count)
    ]


def test_workflow_registry_lists_built_ins_and_supports_custom_registration():
    ids = [w.id for w in list_workflows()]
    assert "direct_pair_transition" in ids
    assert "frozen_world_walkthrough" in ids

    with pytest.raises(ValueError, match="Unknown workflow_id"):
        get_workflow("nonexistent_workflow")

    # Verify custom pluggable workflow registration
    custom_id = "custom_test_workflow"
    register_workflow(
        WorkflowSpec(
            metadata=WorkflowMetadata(
                id=custom_id,
                name="Custom Test",
                tagline="Pluggable test workflow",
                description="Verifies dynamic workflow extensibility.",
                image_model="gemini-nano-banana-3",
                video_model="gemini-omni-1.2-flash",
            ),
            build_agent=lambda: SequentialAgent(name="custom_test_agent", sub_agents=[]),
        )
    )
    assert get_workflow(custom_id).metadata.name == "Custom Test"


def test_frozen_world_scene_graph_continuity_with_and_without_bridge():
    photos = _sample_photos(4)

    # 3 scenes per transition: 3 * 3 = 9 scenes, 4 deduplicated NB3 clean plates (clean_0..clean_3)
    kfs, scenes = build_frozen_world_scene_graph(photos, include_bridge=True)
    assert len(kfs) == 4
    assert all(k["role"] == "clean_plate" for k in kfs)
    assert len(scenes) == 9
    assert scenes[0]["start_keyframe_id"] == "orig_0"
    assert scenes[0]["end_keyframe_id"] == "clean_0"
    assert scenes[-1]["end_keyframe_id"] == "orig_3"
    # Every adjacent scene must share its exact boundary keyframe!
    for i in range(len(scenes) - 1):
        assert scenes[i]["end_keyframe_id"] == scenes[i + 1]["start_keyframe_id"]

    # Compact mode (2 scenes per transition): 3 * 2 = 6 scenes, 3 NB3 clean plates
    kfs_c, scenes_c = build_frozen_world_scene_graph(photos, include_bridge=False)
    assert len(kfs_c) == 3
    assert len(scenes_c) == 6
    for i in range(len(scenes_c) - 1):
        assert scenes_c[i]["end_keyframe_id"] == scenes_c[i + 1]["start_keyframe_id"]


def test_api_workflows_endpoint(tmp_path: Path):
    app = create_app(storage=LocalStorage(tmp_path))
    client = TestClient(app)
    resp = client.get("/api/workflows")
    assert resp.status_code == 200
    data = resp.json()
    wf_ids = {w["id"] for w in data}
    assert {"direct_pair_transition", "frozen_world_walkthrough"}.issubset(wf_ids)

    health = client.get("/api/health").json()
    assert health["models"]["nano_banana_3"] == "gemini-nano-banana-3"
    assert "frozen_world_walkthrough" in health["workflows"]


def _synthetic_mp4_bytes(tmp_path: Path, name: str, color: str) -> bytes:
    out = tmp_path / f"{name}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=640x360:r=24:d=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out.read_bytes()


@pytest.mark.asyncio
async def test_frozen_world_pipeline_end_to_end_mocked_models_real_adk_and_ffmpeg(
    tmp_path: Path, qa_photos
):
    """Runs the real ADK Frozen World workflow + real FFmpeg audio-crossfade stitcher."""
    storage = LocalStorage(tmp_path / "store")
    manager = JobManager(storage=storage)
    project = manager.create_project(
        GenerationConfig(
            workflow_id="frozen_world_walkthrough",
            subject_name="Daniel",
            aspect_ratio="16:9",
            clip_duration_sec=4,
            enable_visual_qa=False,
            include_world_dissolve_bridge=True,
        )
    )

    # Use first 2 QA photos -> 3 scenes (exit_0, dissolve, enter_1) + 2 NB3 keyframes
    pins: dict[str, SubjectPin | None] = {}
    for item in qa_photos[:2]:
        photo = manager.add_photo(project.id, item.filename, item.path.read_bytes())
        pins[photo.id] = SubjectPin(x=item.pin_x, y=item.pin_y)
    project = manager.update_photos(project.id, pins=pins)

    p0, p1 = project.photos[0], project.photos[1]
    fake_profile = SubjectProfile(
        subject_name="Daniel",
        identity_summary="Early 30s man with short dark curly hair and light stubble.",
        evolution_summary="Moves from navy suit at graduation to charcoal shirt at bistro.",
        photos=[
            PhotoAnalysis(
                photo_id=p0.id,
                order_index=0,
                person_description="Daniel standing left in navy suit holding diploma.",
                scene_description="Sunlit university courtyard.",
                pose_and_anchor="Standing left of center holding rolled diploma.",
            ),
            PhotoAnalysis(
                photo_id=p1.id,
                order_index=1,
                person_description="Daniel seated center-right raising a wine glass.",
                scene_description="Warm neighborhood bistro dinner table.",
                pose_and_anchor="Seated in wooden chair at bistro table.",
            ),
        ],
    )
    fake_plan = StoryboardPlan(
        workflow_id="frozen_world_walkthrough",
        story_summary="Daniel unfreezes at graduation, walks into the bistro, and sits in his empty chair.",
        keyframe_specs=[
            KeyframeSpec(
                keyframe_id="clean_0",
                photo_id=p0.id,
                role="clean_plate",
                label="Photo 1 Clean Plate (Empty)",
                edit_prompt="Remove Daniel and his diploma; friends frozen.",
            ),
            KeyframeSpec(
                keyframe_id="clean_1",
                photo_id=p1.id,
                role="clean_plate",
                label="Photo 2 Clean Plate (Empty)",
                edit_prompt="Empty wooden bistro chair where Daniel sat; wine glass removed; friends frozen.",
            ),
        ],
        pair_plans=[
            PairPlan(
                pair_index=0,
                scene_type="photo_exit",
                title="Exit Photo 1",
                origin_photo_id=p0.id,
                target_photo_id=p0.id,
                start_keyframe_id="orig_0",
                end_keyframe_id="clean_0",
                start_frame_label="Photo 1",
                end_frame_label="Photo 1 Empty",
                still_world_lock=True,
                origin_motion="Daniel unfreezes.",
                transition_action="Daniel walks off-screen; everyone else frozen.",
                target_arrival="Scene is empty.",
                video_prompt="Frozen world exit.",
            ),
            PairPlan(
                pair_index=1,
                scene_type="world_dissolve",
                title="Dissolve 1 → 2",
                origin_photo_id=p0.id,
                target_photo_id=p1.id,
                start_keyframe_id="clean_0",
                end_keyframe_id="clean_1",
                start_frame_label="Photo 1 Empty",
                end_frame_label="Photo 2 Empty",
                still_world_lock=False,
                origin_motion="Camera glides forward.",
                transition_action="Empty courtyard dissolves into empty bistro.",
                target_arrival="Arrives at empty bistro.",
                video_prompt="World dissolve.",
            ),
            PairPlan(
                pair_index=2,
                scene_type="photo_entrance",
                title="Enter Photo 2",
                origin_photo_id=p1.id,
                target_photo_id=p1.id,
                start_keyframe_id="clean_1",
                end_keyframe_id="orig_1",
                start_frame_label="Photo 2 Empty",
                end_frame_label="Photo 2",
                still_world_lock=True,
                origin_motion="Empty bistro chair, friends frozen.",
                transition_action="Daniel enters and sits in chair.",
                target_arrival="Daniel settles into exact Photo 2 pose.",
                video_prompt="Frozen world entrance.",
            ),
        ],
    )

    sample_jpg = storage.read_bytes(p0.storage_key)
    clip_bytes = _synthetic_mp4_bytes(tmp_path, "clip", "navy")

    with (
        patch(
            "step_through_agent.workflows.common_stages.analyze_subject_with_gemini4",
            new=AsyncMock(return_value=fake_profile),
        ),
        patch(
            "step_through_agent.workflows.frozen_world._direct_frozen_world_story",
            new=AsyncMock(return_value=fake_plan),
        ),
        patch(
            "step_through_agent.workflows.frozen_world.generate_clean_plate_nb3",
            new=AsyncMock(return_value=(sample_jpg, "gemini-nano-banana-3")),
        ),
        patch(
            "step_through_agent.workflows.common_stages.generate_pair_clip_omni",
            new=AsyncMock(return_value=(clip_bytes, "gemini-omni-1.2-flash")),
        ),
    ):
        result = await run_pipeline_for_project(project, storage=storage)

    assert result.status == "completed"
    assert result.started_at is not None
    assert result.completed_at is not None
    assert result.elapsed_sec is not None and result.elapsed_sec >= 0.0
    assert result.estimated_total_sec is not None and result.estimated_total_sec > 100.0
    assert len(result.pairs) == 3
    assert [p.scene_type for p in result.pairs] == [
        "photo_exit",
        "world_dissolve",
        "photo_entrance",
    ]
    assert all(p.nano_banana_model == "gemini-nano-banana-3" for p in result.pairs)
    assert result.final_video_key is not None

    final_mp4 = storage.materialize_to_path(result.final_video_key, tmp_path / "out")
    probe = probe_video(final_mp4)
    assert probe.has_video and probe.has_audio
    assert probe.width == 1280 and probe.height == 720
    assert probe.duration_sec > 2.5

    # Simulate a server restart mid-run: mark status=generating_clips with clip 0 & 1 ready, clip 2 queued
    resumed_state = manager.get_project(project.id)
    resumed_state.status = "generating_clips"
    resumed_state.pairs[2].status = "queued"
    resumed_state.pairs[2].clip_storage_key = None
    manager.save_project(resumed_state)

    # Fresh JobManager (empty in-memory _tasks) must detect stalled=True
    restarted_manager = JobManager(storage=storage)
    detected = restarted_manager.get_project(project.id)
    assert detected.stalled is True

    # Resuming must skip subject analysis, story director, clean plates, AND already-ready clips 0 & 1
    analyze_mock = AsyncMock()
    director_mock = AsyncMock()
    nb3_mock = AsyncMock()
    omni_mock = AsyncMock(return_value=(clip_bytes, "gemini-omni-1.2-flash"))

    with (
        patch("step_through_agent.workflows.common_stages.analyze_subject_with_gemini4", new=analyze_mock),
        patch("step_through_agent.workflows.frozen_world._direct_frozen_world_story", new=director_mock),
        patch("step_through_agent.workflows.frozen_world.generate_clean_plate_nb3", new=nb3_mock),
        patch("step_through_agent.workflows.common_stages.generate_pair_clip_omni", new=omni_mock),
    ):
        resumed = await run_pipeline_for_project(detected, storage=storage)

    assert resumed.status == "completed"
    assert analyze_mock.call_count == 0
    assert director_mock.call_count == 0
    assert nb3_mock.call_count == 0
    assert omni_mock.call_count == 1  # ONLY the 1 remaining scene was generated!
