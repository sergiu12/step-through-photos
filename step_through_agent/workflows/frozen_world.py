"""Built-in Workflow: Continuous Walkthrough · Two-Phase 3D Morph (Nano Banana 3 + Omni 1.2).

v0.4.0 Decoupled Two-Phase Forward Flow (eliminates back-and-forth motion & cross-dissolves):
For every consecutive photo pair (P_i -> P_{i+1}) across ANY N >= 2 photos:
  - `NanoBanana3KeyframeStage` generates ONE audited bridge keyframe `bridge_i` (`origin_in_target_env`):
      The EXACT ORIGIN subject S_i (wearing Photo i's unchanged clothing/hair/beard) striding
      naturally FORWARD along Photo i+1's open walkway inside TARGET environment E_{i+1}, with
      S_{i+1}'s final spot cleanly empty and bystanders frozen.
  - Phase 1 (`env_evolution`: orig_i -> bridge_i):
      S_i keeps their exact origin look and strides continuously FORWARD along a clear path while
      a smooth Steadicam tracks them and the 3D environment physically evolves from E_i to E_{i+1}.
  - Phase 2 (`subject_morph_arrival`: bridge_i -> orig_{i+1}):
      Target environment E_{i+1} stays locked and frozen while S_i continues their unbroken
      FORWARD stride into their destination spot, smoothly morphing their wardrobe, hair, beard,
      hat, and props into S_{i+1}'s exact look and final Photo i+1 pose.
  - `VideoStitcherStage` splices a crisp, zero-drift photographic camera strobe flash + shutter
      click at every real input photograph (P_0, P_1, ..., P_{N-1}).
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
from step_through_agent.tools.nano_banana_3 import (
    generate_bridge_keyframe_nb3,
    generate_clean_plate_nb3,
    generate_staging_keyframe_nb3,
)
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
    name="Continuous Walkthrough · Two-Phase 3D Morph",
    tagline="Forward-only flow · Phase 1 environment evolution → Phase 2 character morph · camera flash on real photos",
    description=(
        "Generalized for any photo sequence and any person: decouples Environment Evolution from "
        "Character Look Evolution via audited Nano Banana 3 bridge keyframes (`origin_in_target_env`) "
        "so the subject always flows strictly forward with zero back-and-forth motion. Phase 1 "
        "evolves the 3D environment around the origin subject; Phase 2 morphs the subject's outfit, "
        "hair, beard, and props into the target photo while bystanders remain frozen. Verified by "
        "full-video Gemini 4 Neon QA with positive prompt rewriting and punctuated by a synced "
        "photographic camera flash on every real input photograph."
    ),
    image_model="gemini-nano-banana-3",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=True,
    visible_in_ui=True,
    stages=[
        "Subject, Open-Path & Appearance Analyzer (Gemini 4 Neon)",
        "Two-Phase Forward-Flow Director (Gemini 4 Hydrogen)",
        "Parallel Origin-in-Target Bridge Keyframes + QA (Nano Banana 3)",
        "Parallel Omni 1.2 Render + Full-Video Anti-Reverse QA & Positive Rewriting",
        "Zero-Drift FFmpeg Stitch + Photographic Camera Flash on Real Photos",
    ],
)


def build_frozen_world_scene_graph(
    ordered_photos: list[PhotoItem],
    *,
    include_bridge: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Two-Phase Decoupled Forward-Flow graph for ANY N >= 2 photos.

    Returns (required_keyframes, scene_skeletons) with exact boundary continuity:
      - Two-Phase (default, `include_bridge=True`):
          (N-1) bridge keyframes (`bridge_0 .. bridge_{N-2}`, role=`origin_in_target_env`),
          2*(N-1) scenes:
            1. `env_evolution`         (`orig_i -> bridge_i`, still_world_lock=False)
            2. `subject_morph_arrival` (`bridge_i -> orig_{i+1}`, still_world_lock=True)
      - Compact (`include_bridge=False`):
          0 extra keyframes, (N-1) continuous `world_morph` scenes (`orig_i -> orig_{i+1}`).
    """
    n = len(ordered_photos)
    if n < 2:
        raise ValueError("Continuous Walkthrough workflow requires at least 2 photos.")

    required_keyframes: list[dict[str, Any]] = []
    scenes: list[dict[str, Any]] = []
    scene_idx = 0

    for i in range(n - 1):
        origin = ordered_photos[i]
        target = ordered_photos[i + 1]

        if include_bridge:
            bridge_kf_id = f"bridge_{i}"

            required_keyframes.append(
                {
                    "keyframe_id": bridge_kf_id,
                    "photo_id": target.id,
                    "origin_photo_id": origin.id,
                    "photo_index": i + 1,
                    "role": "origin_in_target_env",
                    "label": f"Photo {i + 1} Subject → Photo {i + 2} World",
                }
            )

            # Phase 1: Origin subject moves forward while 3D environment evolves from Photo i -> Photo i+1
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "env_evolution",
                    "title": f"Evolve World {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": bridge_kf_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"World {i + 2} (Origin Look)",
                    "still_world_lock": False,
                }
            )
            scene_idx += 1

            # Phase 2: Subject continues forward inside frozen Photo i+1 world, morphing into Photo i+1 look & pose
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "subject_morph_arrival",
                    "title": f"Morph & Arrive Photo {i + 2}",
                    "origin_photo_id": target.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": bridge_kf_id,
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"World {i + 2} (Origin Look)",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1
        else:
            # Compact single continuous follow-cam morph directly from Photo i to Photo i+1
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_morph",
                    "title": f"Morph {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": False,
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
        target_analysis = analysis_by_id.get(rk["photo_id"])
        origin_analysis = analysis_by_id.get(rk.get("origin_photo_id") or "")
        role = rk["role"]
        if existing_kf:
            existing_kf.photo_id = rk["photo_id"]
            existing_kf.origin_photo_id = rk.get("origin_photo_id")
            existing_kf.role = role
            existing_kf.label = rk["label"]
            final_kfs.append(existing_kf)
        else:
            behind = (
                target_analysis.occlusion_behind_subject
                if target_analysis and target_analysis.occlusion_behind_subject
                else "the empty seat, floor, and background at their destination spot"
            )
            entry_path = (
                target_analysis.entry_path_description
                if target_analysis and target_analysis.entry_path_description
                else "the open foreground walkway leading toward their destination spot"
            )
            origin_look = (
                origin_analysis.appearance_traits
                if origin_analysis and origin_analysis.appearance_traits
                else "their exact clothing, hair, and appearance from the origin photograph"
            )
            default_edit = (
                f"Place {subject} wearing {origin_look} striding naturally forward along {entry_path} "
                f"inside the target environment. Reconstruct {behind} cleanly as empty and ready for "
                "their arrival while every bystander holds their exact frozen pose."
            )
            final_kfs.append(
                KeyframeSpec(
                    keyframe_id=rk["keyframe_id"],
                    photo_id=rk["photo_id"],
                    origin_photo_id=rk.get("origin_photo_id"),
                    role=role,
                    label=rk["label"],
                    edit_prompt=default_edit,
                )
            )
    plan.keyframe_specs = final_kfs

    # Affirmative Omni 1.2 forward Steadicam & frozen-tableau guardrails (strictly positive language)
    affirmative_still_guard = (
        "A smooth Steadicam tracking camera glides continuously forward with the single moving "
        "subject while every bystander and surrounding object holds a crisp, motionless "
        "living-photograph tableau pose."
    )
    affirmative_forward_guard = (
        "The subject moves continuously forward in one unbroken stride as a smooth Steadicam "
        "tracking shot follows them seamlessly."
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
            if sk["still_world_lock"] and "tableau" not in ex.video_prompt.lower():
                ex.video_prompt = f"{ex.video_prompt} {affirmative_still_guard}"
            elif not sk["still_world_lock"] and "steadicam" not in ex.video_prompt.lower():
                ex.video_prompt = f"{ex.video_prompt} {affirmative_forward_guard}"
            final_scenes.append(ex)
        else:
            origin_analysis = analysis_by_id.get(sk["origin_photo_id"])
            target_analysis = analysis_by_id.get(sk["target_photo_id"])
            exit_path = (
                origin_analysis.exit_path_description
                if origin_analysis and origin_analysis.exit_path_description
                else "the open walkway forward"
            )
            entry_path = (
                target_analysis.entry_path_description
                if target_analysis and target_analysis.entry_path_description
                else "the open foreground walkway toward their destination spot"
            )
            if sk["scene_type"] == "env_evolution":
                vp = (
                    f"{subject} smoothly comes to life from their opening pose, turns naturally "
                    f"into {exit_path}, and strides continuously forward wearing their exact "
                    "origin outfit throughout the entire shot. A smooth Steadicam tracking shot "
                    "glides steadily with them as the surrounding 3D architecture, floors, lighting, "
                    "and atmosphere physically evolve and reshape around them into the destination "
                    "environment. Natural footsteps and smoothly transitioning ambient soundscape."
                )
            elif sk["scene_type"] == "subject_morph_arrival":
                vp = (
                    f"{subject} carries their unbroken forward stride along {entry_path} inside "
                    "the established destination environment, gliding naturally to their open spot "
                    "as their clothing, hair, facial hair, and held items smoothly morph in 3D "
                    f"into their exact destination look and final pose. {affirmative_still_guard} "
                    "Soft footsteps and warm, steady room ambience."
                )
            else:
                vp = (
                    f"{subject} strides continuously forward with calm momentum as a smooth "
                    "Steadicam tracking shot follows them. In real-time 3D space around the "
                    "walking subject, the environment and their wardrobe morph seamlessly into "
                    "the destination photograph. Smooth footsteps and natural ambient sound."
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
                    origin_motion=f"{subject} moves continuously forward along the open path.",
                    transition_action=vp,
                    target_arrival="Arrives smoothly in the exact final frame.",
                    video_prompt=vp,
                )
            )
    plan.pair_plans = final_scenes
    return plan


class FrozenWorldStoryDirectorStage(BaseAgent):
    """ADK Stage: Plan two-phase forward-flow storyboard with Gemini 4 Hydrogen."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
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
                f"Resuming saved two-phase walkthrough storyboard "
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
            f"Directing two-phase forward-flow storyboard with {settings.director_model}...",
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
            f"Two-phase storyboard ready: {len(plan.keyframe_specs)} Nano Banana 3 bridge "
            f"keyframes & {len(plan.pair_plans)} parallel scenes planned."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class NanoBanana3KeyframeStage(BaseAgent):
    """ADK Stage: Generate audited origin-in-target bridge keyframes in parallel on Nano Banana 3."""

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
            f"Generating {len(project.storyboard.keyframe_specs)} audited bridge keyframes in parallel on {settings.nano_banana_3_model}...",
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
            target_photo = photo_by_id[kf.photo_id]
            out_key = f"projects/{project.id}/keyframes/{kf.keyframe_id}.jpg"
            # Resume optimization: reuse already-generated keyframe if present in storage
            if storage.exists(out_key):
                kf.storage_key = out_key
                kf.model_used = kf.model_used or settings.nano_banana_3_model
                keyframe_storage[kf.keyframe_id] = out_key
                if kf.role == "clean_plate":
                    target_photo.clean_plate_storage_key = out_key
                return

            target_analysis = analysis_by_id.get(kf.photo_id)
            target_bytes = storage.read_bytes(target_photo.storage_key)

            async with sem:
                if kf.role == "origin_in_target_env" and kf.origin_photo_id:
                    origin_photo = photo_by_id[kf.origin_photo_id]
                    origin_bytes = storage.read_bytes(origin_photo.storage_key)
                    out_bytes, model_used = await generate_bridge_keyframe_nb3(
                        origin_image_bytes=origin_bytes,
                        origin_pin=origin_photo.pin,
                        target_image_bytes=target_bytes,
                        target_pin=target_photo.pin,
                        edit_prompt=kf.edit_prompt,
                        target_held_props=target_analysis.held_props if target_analysis else [],
                        aspect_ratio=project.config.aspect_ratio,
                        enable_qa=project.config.enable_visual_qa,
                        settings=settings,
                    )
                elif kf.role in ("exit_staging", "entrance_staging"):
                    out_bytes, model_used = await generate_staging_keyframe_nb3(
                        original_image_bytes=target_bytes,
                        pin=target_photo.pin,
                        edit_prompt=kf.edit_prompt,
                        held_props=target_analysis.held_props if target_analysis else [],
                        aspect_ratio=project.config.aspect_ratio,
                        settings=settings,
                    )
                else:
                    out_bytes, model_used = await generate_clean_plate_nb3(
                        original_image_bytes=target_bytes,
                        pin=target_photo.pin,
                        edit_prompt=kf.edit_prompt,
                        held_props=target_analysis.held_props if target_analysis else [],
                        aspect_ratio=project.config.aspect_ratio,
                        enable_qa=project.config.enable_visual_qa,
                        settings=settings,
                    )
            storage.write_bytes(out_key, out_bytes, content_type="image/jpeg")
            kf.storage_key = out_key
            kf.model_used = model_used
            keyframe_storage[kf.keyframe_id] = out_key
            if kf.role == "clean_plate":
                target_photo.clean_plate_storage_key = out_key

        await asyncio.gather(*(_render_kf(kf) for kf in project.storyboard.keyframe_specs))

        plan_by_idx = {p.pair_index: p for p in project.storyboard.pair_plans}
        for pair in project.pairs:
            plan = plan_by_idx[pair.pair_index]
            if plan.start_keyframe_id and plan.start_keyframe_id in keyframe_storage:
                pair.start_frame_key = keyframe_storage[plan.start_keyframe_id]
            if plan.end_keyframe_id and plan.end_keyframe_id in keyframe_storage:
                pair.end_frame_key = keyframe_storage[plan.end_keyframe_id]
            pair.nano_banana_model = settings.nano_banana_3_model

        msg = f"All {len(project.storyboard.keyframe_specs)} Nano Banana 3 bridge keyframes audited & ready."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


FROZEN_WORLD_WORKFLOW = create_workflow_from_template(
    metadata=METADATA,
    director_stage_factory=lambda: FrozenWorldStoryDirectorStage(name="frozen_world_story_director"),
    keyframe_stage_factory=lambda: NanoBanana3KeyframeStage(name="nano_banana_3_keyframes"),
    agent_name="frozen_world_walkthrough_pipeline",
)
