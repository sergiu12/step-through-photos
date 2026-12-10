"""Built-in Workflow 2: Frozen World · Subject Walkthrough (Nano Banana 3 + Omni 1.2).

Creative model:
- Inside every photo, ONLY the pinned target person moves; all bystanders & background remain
  frozen still like a living photograph.
- Nano Banana 3 (`gemini-nano-banana-3`) generates clean plates (photo WITHOUT the target person,
  e.g. empty chair at a restaurant table) and exit staging keyframes (person stood up and walking
  toward the frame edge while everyone else stays frozen).
- Multi-scene graph guarantees pixel-exact boundary continuity across parallel Omni 1.2 clips:
    With bridge (default): P_0 -> E_0 -> C_1 -> P_1 -> E_1 -> C_2 -> P_2 ...
      1. photo_exit     (P_i -> E_i)   : subject unfreezes & exits while world stays frozen
      2. world_dissolve (E_i -> C_{i+1}): camera glides, background dissolves, only subject evolves
      3. photo_entrance (C_{i+1} -> P_{i+1}): empty photo -> subject enters & takes exact pose
    Compact (no bridge): P_0 -> C_1 -> P_1 -> C_2 -> P_2 ...
      1. world_dissolve (P_i -> C_{i+1}): subject exits P_i & world dissolves into empty C_{i+1}
      2. photo_entrance (C_{i+1} -> P_{i+1}): empty photo -> subject enters & takes exact pose
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

from step_through_agent.config import Settings
from step_through_agent.prompts import FROZEN_WORLD_DIRECTOR_PROMPT
from step_through_agent.schemas import (
    KeyframeSpec,
    PairPlan,
    PairProgress,
    PhotoItem,
    ProjectState,
    StoryboardPlan,
    WorkflowMetadata,
)
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.nano_banana_3 import (
    generate_clean_plate_nb3,
    generate_staging_keyframe_nb3,
)
from step_through_agent.workflows.base import (
    WorkflowSpec,
    get_runtime,
    load_project,
    save_and_notify,
    text_event,
)
from step_through_agent.workflows.common_stages import (
    ParallelSceneClipGeneratorStage,
    SubjectAnalyzerStage,
    VideoStitcherStage,
)

WORKFLOW_ID = "frozen_world_walkthrough"

METADATA = WorkflowMetadata(
    id=WORKFLOW_ID,
    name="Frozen World · Subject Walkthrough",
    tagline="Only the target person moves · Nano Banana 3 clean plates + multi-scene entry/exit",
    description=(
        "Freezes every bystander and background element like a living photograph while ONLY "
        "the pinned person moves. Uses Nano Banana 3 to generate empty clean plates (e.g., an "
        "empty restaurant chair) and exit staging frames, then renders multi-scene exits, "
        "world-dissolve subject evolution bridges, and entrances in parallel on Omni 1.2."
    ),
    image_model="gemini-nano-banana-3",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=True,
    stages=[
        "Subject & Evolution Analyzer (Gemini 4 Argon)",
        "Frozen-World Story Director (Gemini 4 Neon)",
        "Parallel Clean-Plate & Staging Keyframes (Nano Banana 3)",
        "Parallel Multi-Scene Video Render (Omni 1.2 + Still-World QA)",
        "FFmpeg Stitch + Audio Crossfade",
    ],
)


def build_frozen_world_scene_graph(
    ordered_photos: list[PhotoItem],
    *,
    include_bridge: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic keyframe & multi-scene skeleton with exact boundary continuity.

    Returns (required_keyframes, scene_skeletons).
    """
    if len(ordered_photos) < 2:
        raise ValueError("Frozen World workflow requires at least 2 photos.")

    required_keyframes: list[dict[str, Any]] = []
    scenes: list[dict[str, Any]] = []
    scene_idx = 0

    for i in range(len(ordered_photos) - 1):
        origin = ordered_photos[i]
        target = ordered_photos[i + 1]
        clean_target_id = f"clean_{i + 1}"

        if include_bridge:
            exit_origin_id = f"exit_{i}"
            required_keyframes.append(
                {
                    "keyframe_id": exit_origin_id,
                    "photo_id": origin.id,
                    "photo_index": i,
                    "role": "exit_staging",
                    "label": f"Photo {i + 1} Exit Staging",
                }
            )
            required_keyframes.append(
                {
                    "keyframe_id": clean_target_id,
                    "photo_id": target.id,
                    "photo_index": i + 1,
                    "role": "clean_plate",
                    "label": f"Photo {i + 2} Clean Plate (Empty)",
                }
            )

            # Scene A: Exit from Photo i (frozen world, only subject moves)
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_exit",
                    "title": f"Exit Photo {i + 1}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": origin.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": exit_origin_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 1} Exit",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1

            # Scene B: Camera/world dissolve & subject evolution into Photo i+1 clean plate
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_dissolve",
                    "title": f"Dissolve {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": exit_origin_id,
                    "end_keyframe_id": clean_target_id,
                    "start_frame_label": f"Photo {i + 1} Exit",
                    "end_frame_label": f"Photo {i + 2} Empty",
                    "still_world_lock": False,
                }
            )
            scene_idx += 1

            # Scene C: Entrance into empty Photo i+1 (frozen world, subject walks in & takes pose)
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_entrance",
                    "title": f"Enter Photo {i + 2}",
                    "origin_photo_id": target.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": clean_target_id,
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 2} Empty",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1
        else:
            required_keyframes.append(
                {
                    "keyframe_id": clean_target_id,
                    "photo_id": target.id,
                    "photo_index": i + 1,
                    "role": "clean_plate",
                    "label": f"Photo {i + 2} Clean Plate (Empty)",
                }
            )
            # Scene A: Exit Photo i & dissolve world into empty Photo i+1
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_dissolve",
                    "title": f"Exit {i + 1} → Empty {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": clean_target_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 2} Empty",
                    "still_world_lock": False,
                }
            )
            scene_idx += 1

            # Scene B: Enter empty Photo i+1 & settle into exact original pose
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_entrance",
                    "title": f"Enter Photo {i + 2}",
                    "origin_photo_id": target.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": clean_target_id,
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 2} Empty",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1

    return required_keyframes, scenes


async def _direct_frozen_world_story(
    project: ProjectState, settings: Settings
) -> StoryboardPlan:
    assert project.subject_profile is not None
    ordered = sorted(project.photos, key=lambda p: p.order_index)
    req_keyframes, scene_skeletons = build_frozen_world_scene_graph(
        ordered, include_bridge=project.config.include_world_dissolve_bridge
    )

    director_input = json.dumps(
        {
            "workflow_id": WORKFLOW_ID,
            "target_aspect_ratio": project.config.aspect_ratio,
            "clip_duration_sec": project.config.clip_duration_sec,
            "style_prompt": project.config.style_prompt,
            "subject_profile": project.subject_profile.model_dump(mode="json"),
            "required_keyframes": req_keyframes,
            "required_scene_chain": scene_skeletons,
        },
        indent=2,
    )

    client = create_genai_client(settings)

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.director_model,
            contents=director_input,
            config=types.GenerateContentConfig(
                system_instruction=FROZEN_WORLD_DIRECTOR_PROMPT,
                response_mime_type="application/json",
                response_schema=StoryboardPlan,
                temperature=0.35,
            ),
        )

    resp = await run_with_retry(_call, attempts=3, label="gemini4_frozen_world_director")
    plan = StoryboardPlan.model_validate_json(resp.text)
    plan.workflow_id = WORKFLOW_ID

    # Enforce hard invariants so every required keyframe & scene in the chain exists
    subject = project.subject_profile.subject_name
    kf_by_id = {k.keyframe_id: k for k in plan.keyframe_specs}
    final_kfs: list[KeyframeSpec] = []
    for rk in req_keyframes:
        existing_kf = kf_by_id.get(rk["keyframe_id"])
        if existing_kf:
            existing_kf.photo_id = rk["photo_id"]
            existing_kf.role = rk["role"]
            existing_kf.label = rk["label"]
            final_kfs.append(existing_kf)
        else:
            default_prompt = (
                f"Remove ONLY {subject} completely and reconstruct the empty chair, floor, and "
                "background behind them while keeping every other person frozen identically."
                if rk["role"] == "clean_plate"
                else f"Show ONLY {subject} having stood up and walked to the right edge of the frame "
                "ready to exit, leaving their original spot empty while everyone else stays frozen."
            )
            final_kfs.append(
                KeyframeSpec(
                    keyframe_id=rk["keyframe_id"],
                    photo_id=rk["photo_id"],
                    role=rk["role"],
                    label=rk["label"],
                    edit_prompt=default_prompt,
                )
            )
    plan.keyframe_specs = final_kfs

    plan_by_idx = {p.pair_index: p for p in plan.pair_plans}
    final_scenes: list[PairPlan] = []
    for sk in scene_skeletons:
        idx = sk["pair_index"]
        ex = plan_by_idx.get(idx)
        if ex:
            ex.scene_type = sk["scene_type"]
            ex.origin_photo_id = sk["origin_photo_id"]
            ex.target_photo_id = sk["target_photo_id"]
            ex.start_keyframe_id = sk["start_keyframe_id"]
            ex.end_keyframe_id = sk["end_keyframe_id"]
            ex.start_frame_label = sk["start_frame_label"]
            ex.end_frame_label = sk["end_frame_label"]
            ex.still_world_lock = sk["still_world_lock"]
            ex.title = ex.title or sk["title"]
            final_scenes.append(ex)
        else:
            still_clause = (
                "Keep the camera locked and EVERY OTHER person, object, and background element "
                "100% frozen still like a time-stopped photograph; ONLY "
                f"{subject} moves smoothly."
                if sk["still_world_lock"]
                else (
                    f"Glide the camera smoothly with {subject}; dissolve the frozen origin "
                    "background and bystanders cleanly into the empty destination photograph "
                    f"while ONLY {subject} evolves naturally in appearance and clothing."
                )
            )
            final_scenes.append(
                PairPlan(
                    pair_index=idx,
                    scene_type=sk["scene_type"],
                    title=sk["title"],
                    origin_photo_id=sk["origin_photo_id"],
                    target_photo_id=sk["target_photo_id"],
                    start_keyframe_id=sk["start_keyframe_id"],
                    end_keyframe_id=sk["end_keyframe_id"],
                    start_frame_label=sk["start_frame_label"],
                    end_frame_label=sk["end_frame_label"],
                    still_world_lock=sk["still_world_lock"],
                    origin_motion=f"{subject} begins moving naturally.",
                    transition_action=still_clause,
                    target_arrival=f"{subject} arrives cleanly in the final frame.",
                    video_prompt=(
                        f"Use the first image as the exact starting frame and the second image "
                        f"as the exact final frame. {still_clause}"
                    ),
                )
            )
    plan.pair_plans = final_scenes
    return plan


class FrozenWorldStoryDirectorStage(BaseAgent):
    """ADK Stage: Plan entrance/exit story, clean plates, and multi-scene graph with Gemini 4 Neon."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        project.status = "directing"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Crafting frozen-world entrance/exit story with {settings.director_model}...",
        )
        plan = await _direct_frozen_world_story(project, settings)
        project.storyboard = plan
        project.pairs = [
            PairProgress(
                pair_index=p.pair_index,
                scene_type=p.scene_type,
                title=p.title,
                origin_photo_id=p.origin_photo_id,
                target_photo_id=p.target_photo_id,
                start_frame_label=p.start_frame_label,
                end_frame_label=p.end_frame_label,
                status="queued",
            )
            for p in plan.pair_plans
        ]
        msg = (
            f"Frozen-world storyboard ready: {len(plan.keyframe_specs)} Nano Banana 3 keyframes "
            f"& {len(plan.pair_plans)} parallel scenes planned."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class NanoBanana3KeyframeStage(BaseAgent):
    """ADK Stage: Generate all clean plates & exit staging keyframes in parallel with Nano Banana 3."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        assert project.storyboard is not None
        project.status = "preparing_frames"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Generating {len(project.storyboard.keyframe_specs)} clean-plate & staging keyframes in parallel with {settings.nano_banana_3_model}...",
        )

        ordered = sorted(project.photos, key=lambda p: p.order_index)
        photo_by_id = {p.id: p for p in ordered}
        keyframe_storage: dict[str, str] = {
            f"orig_{idx}": photo.storage_key for idx, photo in enumerate(ordered)
        }
        sem = asyncio.Semaphore(settings.max_parallel_clips)

        async def _render_kf(kf: KeyframeSpec) -> None:
            photo = photo_by_id[kf.photo_id]
            orig_bytes = storage.read_bytes(photo.storage_key)
            async with sem:
                if kf.role == "clean_plate":
                    out_bytes, model_used = await generate_clean_plate_nb3(
                        original_image_bytes=orig_bytes,
                        pin=photo.pin,
                        edit_prompt=kf.edit_prompt,
                        aspect_ratio=project.config.aspect_ratio,
                        settings=settings,
                    )
                else:
                    out_bytes, model_used = await generate_staging_keyframe_nb3(
                        original_image_bytes=orig_bytes,
                        pin=photo.pin,
                        edit_prompt=kf.edit_prompt,
                        aspect_ratio=project.config.aspect_ratio,
                        settings=settings,
                    )
            out_key = f"projects/{project.id}/keyframes/{kf.keyframe_id}.jpg"
            storage.write_bytes(out_key, out_bytes, content_type="image/jpeg")
            kf.storage_key = out_key
            kf.model_used = model_used
            keyframe_storage[kf.keyframe_id] = out_key
            if kf.role == "clean_plate":
                photo.clean_plate_storage_key = out_key
            elif kf.role == "exit_staging":
                photo.exit_staging_storage_key = out_key

        await asyncio.gather(*(_render_kf(kf) for kf in project.storyboard.keyframe_specs))

        # Bind exact start & end frame storage keys onto every scene in project.pairs
        plan_by_idx = {p.pair_index: p for p in project.storyboard.pair_plans}
        for pair in project.pairs:
            plan = plan_by_idx[pair.pair_index]
            if plan.start_keyframe_id and plan.start_keyframe_id in keyframe_storage:
                pair.start_frame_key = keyframe_storage[plan.start_keyframe_id]
            if plan.end_keyframe_id and plan.end_keyframe_id in keyframe_storage:
                pair.end_frame_key = keyframe_storage[plan.end_keyframe_id]
            pair.nano_banana_model = settings.nano_banana_3_model

        msg = f"All {len(project.storyboard.keyframe_specs)} Nano Banana 3 keyframes generated & locked."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


def build_frozen_world_agent() -> SequentialAgent:
    return SequentialAgent(
        name="frozen_world_walkthrough_pipeline",
        description=METADATA.description,
        sub_agents=[
            SubjectAnalyzerStage(name="subject_analyzer"),
            FrozenWorldStoryDirectorStage(name="frozen_world_story_director"),
            NanoBanana3KeyframeStage(name="nano_banana_3_keyframes"),
            ParallelSceneClipGeneratorStage(name="parallel_scene_generator"),
            VideoStitcherStage(name="video_stitcher"),
        ],
    )


FROZEN_WORLD_WORKFLOW = WorkflowSpec(
    metadata=METADATA,
    build_agent=build_frozen_world_agent,
)
