"""Built-in Workflow 2: Frozen World · Subject Walkthrough (Nano Banana 3 + Omni 1.2).

Generalized to ANY sequence of photos (2..N) and ANY target person (any age, outfit,
pose, solo or crowded group, indoor or outdoor):
- `SubjectAnalyzerStage` extracts per-photo `pose_and_anchor`, `held_props`,
  `occlusion_behind_subject`, `natural_exit_direction`, `natural_entry_direction`,
  and `appearance_traits`.
- `NanoBanana3KeyframeStage` generates ONE deduplicated clean plate `C_i` per photo
  (removing ONLY the pinned person AND their `held_props`, reconstructing the vacated
  space behind them, and self-auditing each clean plate with Gemini 4 Neon).
- Universal seamless scene graph (zero duplicate-person spawning):
    With bridge (default): P_0 -> C_0 -> C_1 -> P_1 -> C_1 -> C_2 -> P_2 ...
      1. photo_exit     (P_i -> C_i)   : time-stopped statue lock; ONLY subject unfreezes & walks off-screen
      2. world_dissolve (C_i -> C_{i+1}): pure atmospheric camera dissolve between empty frozen worlds
      3. photo_entrance (C_{i+1} -> P_{i+1}): empty photo -> evolved subject enters & settles into exact pose
    Compact (no bridge): P_0 -> C_1 -> P_1 -> C_2 -> P_2 ...
      1. world_dissolve (P_i -> C_{i+1}): subject exits & world dissolves into empty C_{i+1}
      2. photo_entrance (C_{i+1} -> P_{i+1}): empty photo -> evolved subject enters & settles into exact pose
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent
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
from step_through_agent.tools.nano_banana_3 import generate_clean_plate_nb3
from step_through_agent.workflows.base import (
    create_workflow_from_template,
    get_runtime,
    load_project,
    save_and_notify,
    text_event,
)

WORKFLOW_ID = "frozen_world_walkthrough"

METADATA = WorkflowMetadata(
    id=WORKFLOW_ID,
    name="Frozen World · Subject Walkthrough",
    tagline="Only the target person moves · Nano Banana 3 clean plates + multi-scene entry/exit",
    description=(
        "Generalized for any photo sequence and any person: freezes every bystander and "
        "background element like a living photograph while ONLY the pinned person moves. "
        "Uses Nano Banana 3 (with held-prop removal & clean-plate QA) to generate empty "
        "clean plates, then renders multi-scene exits, world dissolves, and entrances in "
        "parallel on Omni 1.2."
    ),
    image_model="gemini-nano-banana-3",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=True,
    stages=[
        "Generalized Subject, Prop & Evolution Analyzer (Gemini 4 Neon)",
        "Frozen-World Story Director (Gemini 4 Hydrogen)",
        "Parallel Clean Plates + Clean-Plate QA (Nano Banana 3)",
        "Parallel Multi-Scene Video Render (Omni 1.2 + Still-World QA)",
        "FFmpeg Stitch + 150ms Audio Crossfade",
    ],
)


def build_frozen_world_scene_graph(
    ordered_photos: list[PhotoItem],
    *,
    include_bridge: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build universal deduplicated clean-plate & multi-scene graph for ANY N >= 2 photos.

    Returns (required_keyframes, scene_skeletons) with exact boundary continuity:
      - With bridge: N clean plates (`clean_0 .. clean_{N-1}`), 3*(N-1) scenes
        (`orig_i -> clean_i -> clean_{i+1} -> orig_{i+1}`).
      - Compact: N-1 clean plates (`clean_1 .. clean_{N-1}`), 2*(N-1) scenes
        (`orig_i -> clean_{i+1} -> orig_{i+1}`).
    """
    n = len(ordered_photos)
    if n < 2:
        raise ValueError("Frozen World workflow requires at least 2 photos.")

    # Deduplicated clean plates: bridge mode needs clean_0..clean_{N-1}; compact needs clean_1..clean_{N-1}
    start_kf_idx = 0 if include_bridge else 1
    required_keyframes: list[dict[str, Any]] = [
        {
            "keyframe_id": f"clean_{idx}",
            "photo_id": ordered_photos[idx].id,
            "photo_index": idx,
            "role": "clean_plate",
            "label": f"Photo {idx + 1} Clean Plate (Empty)",
        }
        for idx in range(start_kf_idx, n)
    ]

    scenes: list[dict[str, Any]] = []
    scene_idx = 0

    for i in range(n - 1):
        origin = ordered_photos[i]
        target = ordered_photos[i + 1]
        clean_origin_id = f"clean_{i}"
        clean_target_id = f"clean_{i + 1}"

        if include_bridge:
            # Scene A: Exit from Photo i off-screen into empty Clean Plate i (eliminates subject duplication!)
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_exit",
                    "title": f"Exit Photo {i + 1}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": origin.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": clean_origin_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 1} Empty",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1

            # Scene B: Pure atmospheric world dissolve between empty Clean Plate i and empty Clean Plate i+1
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_dissolve",
                    "title": f"Dissolve {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": clean_origin_id,
                    "end_keyframe_id": clean_target_id,
                    "start_frame_label": f"Photo {i + 1} Empty",
                    "end_frame_label": f"Photo {i + 2} Empty",
                    "still_world_lock": False,
                }
            )
            scene_idx += 1

            # Scene C: Entrance into empty Clean Plate i+1 -> subject arrives in exact Original Photo i+1 pose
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
            # Compact Scene A: Exit Photo i & dissolve into empty Clean Plate i+1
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

            # Compact Scene B: Enter empty Clean Plate i+1 & settle into exact Original Photo i+1 pose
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
                temperature=0.3,
            ),
        )

    resp = await run_with_retry(_call, attempts=3, label="gemini4_frozen_world_director")
    plan = StoryboardPlan.model_validate_json(resp.text)
    plan.workflow_id = WORKFLOW_ID

    subject = project.subject_profile.subject_name
    analysis_by_id = {a.photo_id: a for a in project.subject_profile.photos}
    kf_by_id = {k.keyframe_id: k for k in plan.keyframe_specs}
    final_kfs: list[KeyframeSpec] = []
    for rk in req_keyframes:
        existing_kf = kf_by_id.get(rk["keyframe_id"])
        analysis = analysis_by_id.get(rk["photo_id"])
        if existing_kf:
            existing_kf.photo_id = rk["photo_id"]
            existing_kf.role = "clean_plate"
            existing_kf.label = rk["label"]
            final_kfs.append(existing_kf)
        else:
            behind = (
                analysis.occlusion_behind_subject
                if analysis and analysis.occlusion_behind_subject
                else "the empty seat, floor, and background behind the removed person"
            )
            final_kfs.append(
                KeyframeSpec(
                    keyframe_id=rk["keyframe_id"],
                    photo_id=rk["photo_id"],
                    role="clean_plate",
                    label=rk["label"],
                    edit_prompt=(
                        f"Remove ONLY {subject} and any items they are holding; reconstruct "
                        f"{behind} while keeping every other person 100% frozen and identical."
                    ),
                )
            )
    plan.keyframe_specs = final_kfs

    # Hard-lock anti-duplication & statue-freeze guardrails onto every still_world_lock prompt
    statue_guard = (
        "CRITICAL: Camera is 100% locked on a tripod. Every other person and background element "
        "is frozen like a paused photograph / wax statue with ZERO blinking, head turns, or hand "
        "movement. ONLY the single target person moves; NEVER spawn a duplicate copy of them."
    )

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
            if sk["still_world_lock"] and "wax statue" not in ex.video_prompt.lower():
                ex.video_prompt = f"{ex.video_prompt} {statue_guard}"
            final_scenes.append(ex)
        else:
            origin_analysis = analysis_by_id.get(sk["origin_photo_id"])
            exit_dir = origin_analysis.natural_exit_direction if origin_analysis else "right"
            entry_dir = origin_analysis.natural_entry_direction if origin_analysis else "left"
            if sk["scene_type"] == "photo_exit":
                vp = (
                    f"Use the first image as the exact starting frame and the second image as the "
                    f"exact final frame. {statue_guard} {subject} unfreezes, takes their held items, "
                    f"and walks cleanly off-screen toward the {exit_dir} edge, leaving the scene empty."
                )
            elif sk["scene_type"] == "photo_entrance":
                vp = (
                    f"Use the first image as the exact starting frame and the second image as the "
                    f"exact final frame. {statue_guard} {subject} walks in from the {entry_dir} edge, "
                    "moves directly to their spot, and settles into their exact pose in the final photo."
                )
            else:
                vp = (
                    "Use the first image as the exact starting frame and the second image as the "
                    "exact final frame. Smoothly glide the camera forward as the frozen origin "
                    "environment dissolves seamlessly into the frozen destination environment."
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
                    transition_action=vp,
                    target_arrival="Arrives cleanly on the exact final frame.",
                    video_prompt=vp,
                )
            )
    plan.pair_plans = final_scenes
    return plan


class FrozenWorldStoryDirectorStage(BaseAgent):
    """ADK Stage: Plan generalized entrance/exit story & clean-plate scene graph with Gemini 4 Hydrogen."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        # Resume optimization: reuse existing storyboard & ready clips if workflow & photos match
        expected_kfs, expected_scenes = build_frozen_world_scene_graph(
            sorted(project.photos, key=lambda p: p.order_index),
            include_bridge=project.config.include_world_dissolve_bridge,
        )
        if (
            project.storyboard is not None
            and project.storyboard.workflow_id == WORKFLOW_ID
            and len(project.storyboard.pair_plans) == len(expected_scenes)
            and len(project.storyboard.keyframe_specs) == len(expected_kfs)
            and len(project.pairs) == len(expected_scenes)
        ):
            ready_cnt = sum(1 for p in project.pairs if p.status == "ready")
            msg = (
                f"Resuming saved frozen-world storyboard "
                f"({ready_cnt}/{len(project.pairs)} scenes already rendered)."
            )
            await save_and_notify(ctx, project, storage, callback, msg)
            yield text_event(self.name, msg)
            return

        project.status = "directing"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Crafting generalized frozen-world story with {settings.director_model}...",
        )
        plan = await _direct_frozen_world_story(project, settings)
        prev_pairs_by_idx = {p.pair_index: p for p in project.pairs}
        project.storyboard = plan
        rebuilt_pairs: list[PairProgress] = []
        for p in plan.pair_plans:
            prev = prev_pairs_by_idx.get(p.pair_index)
            if (
                prev
                and prev.status == "ready"
                and prev.scene_type == p.scene_type
                and prev.origin_photo_id == p.origin_photo_id
                and prev.target_photo_id == p.target_photo_id
                and prev.clip_storage_key
                and storage.exists(prev.clip_storage_key)
            ):
                rebuilt_pairs.append(prev)
            else:
                rebuilt_pairs.append(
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
                )
        project.pairs = rebuilt_pairs
        msg = (
            f"Frozen-world storyboard ready: {len(plan.keyframe_specs)} Nano Banana 3 clean plates "
            f"& {len(plan.pair_plans)} parallel scenes planned."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class NanoBanana3KeyframeStage(BaseAgent):
    """ADK Stage: Generate deduplicated clean plates in parallel with Nano Banana 3 + QA audit."""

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
            f"Generating {len(project.storyboard.keyframe_specs)} clean plates (with held-prop removal & QA) in parallel on {settings.nano_banana_3_model}...",
        )

        ordered = sorted(project.photos, key=lambda p: p.order_index)
        photo_by_id = {p.id: p for p in ordered}
        analysis_by_id = (
            {a.photo_id: a for a in project.subject_profile.photos}
            if project.subject_profile
            else {}
        )
        keyframe_storage: dict[str, str] = {
            f"orig_{idx}": photo.storage_key for idx, photo in enumerate(ordered)
        }
        sem = asyncio.Semaphore(settings.max_parallel_clips)

        async def _render_kf(kf: KeyframeSpec) -> None:
            photo = photo_by_id[kf.photo_id]
            out_key = f"projects/{project.id}/keyframes/{kf.keyframe_id}.jpg"
            # Resume optimization: reuse already-generated clean plate if present in storage
            if storage.exists(out_key):
                kf.storage_key = out_key
                kf.model_used = kf.model_used or settings.nano_banana_3_model
                keyframe_storage[kf.keyframe_id] = out_key
                photo.clean_plate_storage_key = out_key
                return

            analysis = analysis_by_id.get(kf.photo_id)
            orig_bytes = storage.read_bytes(photo.storage_key)
            async with sem:
                out_bytes, model_used = await generate_clean_plate_nb3(
                    original_image_bytes=orig_bytes,
                    pin=photo.pin,
                    edit_prompt=kf.edit_prompt,
                    held_props=analysis.held_props if analysis else [],
                    aspect_ratio=project.config.aspect_ratio,
                    enable_qa=project.config.enable_visual_qa,
                    settings=settings,
                )
            storage.write_bytes(out_key, out_bytes, content_type="image/jpeg")
            kf.storage_key = out_key
            kf.model_used = model_used
            keyframe_storage[kf.keyframe_id] = out_key
            photo.clean_plate_storage_key = out_key

        await asyncio.gather(*(_render_kf(kf) for kf in project.storyboard.keyframe_specs))

        plan_by_idx = {p.pair_index: p for p in project.storyboard.pair_plans}
        for pair in project.pairs:
            plan = plan_by_idx[pair.pair_index]
            if plan.start_keyframe_id and plan.start_keyframe_id in keyframe_storage:
                pair.start_frame_key = keyframe_storage[plan.start_keyframe_id]
            if plan.end_keyframe_id and plan.end_keyframe_id in keyframe_storage:
                pair.end_frame_key = keyframe_storage[plan.end_keyframe_id]
            pair.nano_banana_model = settings.nano_banana_3_model

        msg = f"All {len(project.storyboard.keyframe_specs)} Nano Banana 3 clean plates verified & locked."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


FROZEN_WORLD_WORKFLOW = create_workflow_from_template(
    metadata=METADATA,
    director_stage_factory=lambda: FrozenWorldStoryDirectorStage(name="frozen_world_story_director"),
    keyframe_stage_factory=lambda: NanoBanana3KeyframeStage(name="nano_banana_3_keyframes"),
    agent_name="frozen_world_walkthrough_pipeline",
)
