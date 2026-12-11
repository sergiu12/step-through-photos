"""Built-in Workflow 2: Frozen World · Subject Walkthrough (Nano Banana 3 + Omni 1.2).

Generalized to ANY sequence of photos (2..N) and ANY target person (any age, outfit,
pose, solo or crowded group, indoor or outdoor):
- `SubjectAnalyzerStage` extracts per-photo `pose_and_anchor`, `held_props`,
  `occlusion_behind_subject`, `exit_path_description`, `entry_path_description`,
  and `appearance_traits`.
- `NanoBanana3KeyframeStage` generates continuous follow-cam staging keyframes
  (`exit_i` and `entry_{i+1}`) where the target person is actively walking along
  a real open architectural path (aisle, doorway, foreground walkway) while their
  vacated spot is cleanly reconstructed and bystanders remain frozen.
- Universal continuous follow-cam scene graph (subject stays on-camera across every
  transition, eliminating empty cross-dissolves and pop-in spawns):
    With bridge (default): P_0 -> exit_0 -> entry_1 -> P_1 -> exit_1 -> entry_2 -> P_2 ...
      1. photo_exit     (orig_i -> exit_i)      : Steadicam tracks subject unfreezing & walking along real open exit path
      2. world_morph    (exit_i -> entry_{i+1}) : Continuous follow-cam; 3D environment & wardrobe/hair/beard morph seamlessly
      3. photo_entrance (entry_{i+1} -> orig_{i+1}): Steadicam follows subject from natural entry path into exact photo pose
    Compact (no bridge): P_0 -> P_1 -> P_2 ...
      1. world_morph    (orig_i -> orig_{i+1})  : Continuous follow-cam exit, 3D environment/appearance morph, and natural arrival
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
    name="Frozen World · Subject Walkthrough",
    tagline="Continuous follow-cam · 3D environment & character morphing · camera flash on real photos",
    description=(
        "Generalized for any photo sequence and any person: freezes every bystander and "
        "background element like a living photograph while ONLY the pinned person moves. "
        "Uses Nano Banana 3 staging keyframes along real open architectural paths so the "
        "camera continuously follows the subject across 3D environment and wardrobe morphs "
        "on Omni 1.2, verified by full-video Gemini 4 Neon QA and positive prompt rewriting, "
        "with deterministic camera flashes at every real input photograph."
    ),
    image_model="gemini-nano-banana-3",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=True,
    stages=[
        "Subject, Open-Path & Appearance Analyzer (Gemini 4 Neon)",
        "Continuous Follow-Cam & Morph Director (Gemini 4 Hydrogen)",
        "Parallel Exit/Entry Staging Keyframes (Nano Banana 3)",
        "Parallel Omni 1.2 Video Render + Full-Video QA & Positive Rewriting",
        "FFmpeg Stitch + Deterministic Camera Flash + Audio Crossfade",
    ],
)


def build_frozen_world_scene_graph(
    ordered_photos: list[PhotoItem],
    *,
    include_bridge: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build continuous follow-cam staging-keyframe & multi-scene graph for ANY N >= 2 photos.

    Returns (required_keyframes, scene_skeletons) with exact boundary continuity:
      - With bridge: 2*(N-1) staging keyframes (`exit_0..exit_{N-2}` and `entry_1..entry_{N-1}`),
        3*(N-1) scenes (`orig_i -> exit_i -> entry_{i+1} -> orig_{i+1}`).
      - Compact: 0 extra keyframes, (N-1) continuous `world_morph` scenes (`orig_i -> orig_{i+1}`).
    """
    n = len(ordered_photos)
    if n < 2:
        raise ValueError("Frozen World workflow requires at least 2 photos.")

    required_keyframes: list[dict[str, Any]] = []
    scenes: list[dict[str, Any]] = []
    scene_idx = 0

    for i in range(n - 1):
        origin = ordered_photos[i]
        target = ordered_photos[i + 1]

        if include_bridge:
            exit_kf_id = f"exit_{i}"
            entry_kf_id = f"entry_{i + 1}"

            required_keyframes.append(
                {
                    "keyframe_id": exit_kf_id,
                    "photo_id": origin.id,
                    "photo_index": i,
                    "role": "exit_staging",
                    "label": f"Photo {i + 1} Exit Path",
                }
            )
            required_keyframes.append(
                {
                    "keyframe_id": entry_kf_id,
                    "photo_id": target.id,
                    "photo_index": i + 1,
                    "role": "entrance_staging",
                    "label": f"Photo {i + 2} Entry Path",
                }
            )

            # Scene A: Natural exit along open path in Photo i with Steadicam follow-cam
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_exit",
                    "title": f"Exit Photo {i + 1}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": origin.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": exit_kf_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 1} Exit Path",
                    "still_world_lock": True,
                }
            )
            scene_idx += 1

            # Scene B: Continuous follow-cam 3D environment & character morph (exit_i -> entry_{i+1})
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_morph",
                    "title": f"Morph {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": exit_kf_id,
                    "end_keyframe_id": entry_kf_id,
                    "start_frame_label": f"Photo {i + 1} Exit Path",
                    "end_frame_label": f"Photo {i + 2} Entry Path",
                    "still_world_lock": False,
                }
            )
            scene_idx += 1

            # Scene C: Natural Steadicam entrance along open path into exact Original Photo i+1 pose
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "photo_entrance",
                    "title": f"Enter Photo {i + 2}",
                    "origin_photo_id": target.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": entry_kf_id,
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 2} Entry Path",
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
        analysis = analysis_by_id.get(rk["photo_id"])
        role = rk["role"]
        if existing_kf:
            existing_kf.photo_id = rk["photo_id"]
            existing_kf.role = role
            existing_kf.label = rk["label"]
            final_kfs.append(existing_kf)
        else:
            behind = (
                analysis.occlusion_behind_subject
                if analysis and analysis.occlusion_behind_subject
                else "the empty seat, floor, and background behind their original position"
            )
            if role == "exit_staging":
                exit_path = (
                    analysis.exit_path_description
                    if analysis and analysis.exit_path_description
                    else f"the clear open walkway toward the {analysis.natural_exit_direction if analysis else 'right'} side"
                )
                default_edit = (
                    f"Show {subject} having risen from their original position and walking naturally "
                    f"in mid-stride along {exit_path}, framed clearly by a following camera. "
                    f"Reconstruct {behind} as cleanly empty while every other person remains frozen "
                    "in their exact original pose."
                )
            elif role == "entrance_staging":
                entry_path = (
                    analysis.entry_path_description
                    if analysis and analysis.entry_path_description
                    else f"the open foreground walkway from the {analysis.natural_entry_direction if analysis else 'left'} side"
                )
                default_edit = (
                    f"Show {subject} walking naturally into the scene along {entry_path}, heading "
                    f"toward their unoccupied destination spot. Reconstruct {behind} as cleanly "
                    "empty and ready for their arrival while every other person remains frozen in "
                    "their exact original pose."
                )
            else:
                default_edit = (
                    f"Remove ONLY {subject} and any items they are holding; reconstruct "
                    f"{behind} while keeping every other person completely frozen and identical."
                )
            final_kfs.append(
                KeyframeSpec(
                    keyframe_id=rk["keyframe_id"],
                    photo_id=rk["photo_id"],
                    role=role,
                    label=rk["label"],
                    edit_prompt=default_edit,
                )
            )
    plan.keyframe_specs = final_kfs

    # Affirmative Omni 1.2 Steadicam + Frozen Tableau guardrail (strictly positive language)
    affirmative_still_guard = (
        "A smooth Steadicam tracking camera follows the single moving subject continuously while "
        "every bystander and surrounding background element holds completely still like a living "
        "photographic tableau."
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
            final_scenes.append(ex)
        else:
            origin_analysis = analysis_by_id.get(sk["origin_photo_id"])
            target_analysis = analysis_by_id.get(sk["target_photo_id"])
            exit_path = (
                origin_analysis.exit_path_description
                if origin_analysis and origin_analysis.exit_path_description
                else "the open walkway toward the exit"
            )
            entry_path = (
                target_analysis.entry_path_description
                if target_analysis and target_analysis.entry_path_description
                else "the open foreground walkway into the room"
            )
            if sk["scene_type"] == "photo_exit":
                vp = (
                    f"{subject} smoothly comes to life from their exact pose in the opening photograph, "
                    f"rises gracefully, and walks at an unhurried natural pace along {exit_path}. "
                    f"{affirmative_still_guard} Soft footsteps and gentle room ambience."
                )
            elif sk["scene_type"] == "photo_entrance":
                vp = (
                    f"{subject} continues walking smoothly along {entry_path}, stepping naturally "
                    "to their destination spot and settling effortlessly into their exact pose in "
                    f"the final photograph. {affirmative_still_guard} Soft footsteps and warm room tone."
                )
            else:
                vp = (
                    f"{subject} strides forward with calm, natural momentum as a continuous Steadicam "
                    "tracking shot glides smoothly alongside them. In real-time 3D space around the "
                    "walking subject, the architecture, surfaces, lighting, and atmosphere physically "
                    "morph into the new setting while the subject's wardrobe and appearance transform "
                    "seamlessly into their destination look. Smoothly transitioning footsteps and ambient soundscape."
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
                    origin_motion=f"{subject} moves naturally along the open path.",
                    transition_action=vp,
                    target_arrival="Settles smoothly into the exact final frame.",
                    video_prompt=vp,
                )
            )
    plan.pair_plans = final_scenes
    return plan


class FrozenWorldStoryDirectorStage(BaseAgent):
    """ADK Stage: Plan continuous follow-cam & 3D morph storyboard with Gemini 4 Hydrogen."""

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
            f"Directing continuous follow-cam & 3D morph storyboard with {settings.director_model}...",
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
            f"Frozen-world storyboard ready: {len(plan.keyframe_specs)} Nano Banana 3 staging "
            f"keyframes & {len(plan.pair_plans)} parallel scenes planned."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class NanoBanana3KeyframeStage(BaseAgent):
    """ADK Stage: Generate exit/entrance staging keyframes (or clean plates) in parallel with Nano Banana 3."""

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
            f"Generating {len(project.storyboard.keyframe_specs)} staging keyframes in parallel on {settings.nano_banana_3_model}...",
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
            # Resume optimization: reuse already-generated keyframe if present in storage
            if storage.exists(out_key):
                kf.storage_key = out_key
                kf.model_used = kf.model_used or settings.nano_banana_3_model
                keyframe_storage[kf.keyframe_id] = out_key
                if kf.role == "clean_plate":
                    photo.clean_plate_storage_key = out_key
                return

            analysis = analysis_by_id.get(kf.photo_id)
            orig_bytes = storage.read_bytes(photo.storage_key)
            async with sem:
                if kf.role in ("exit_staging", "entrance_staging"):
                    out_bytes, model_used = await generate_staging_keyframe_nb3(
                        original_image_bytes=orig_bytes,
                        pin=photo.pin,
                        edit_prompt=kf.edit_prompt,
                        held_props=analysis.held_props if analysis else [],
                        aspect_ratio=project.config.aspect_ratio,
                        settings=settings,
                    )
                else:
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
            if kf.role == "clean_plate":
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

        msg = f"All {len(project.storyboard.keyframe_specs)} Nano Banana 3 staging keyframes ready."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


FROZEN_WORLD_WORKFLOW = create_workflow_from_template(
    metadata=METADATA,
    director_stage_factory=lambda: FrozenWorldStoryDirectorStage(name="frozen_world_story_director"),
    keyframe_stage_factory=lambda: NanoBanana3KeyframeStage(name="nano_banana_3_keyframes"),
    agent_name="frozen_world_walkthrough_pipeline",
)
