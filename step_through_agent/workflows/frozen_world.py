"""Built-in Workflow: Adaptive Continuous Walkthrough (Nano Banana 3 + Omni 1.2).

v0.5.0 Unified Adaptive Forward-Flow Architecture (All 10 Quality Upgrades):
  - No artificial split between environment morph and character morph!
  - Standing / unobstructed photos (`seated_behind_obstacle=False`):
      1 unbroken continuous `world_morph` scene (`orig_i -> orig_{i+1}`, 6-8s adaptive) —
      eliminating mid-walk stitch pauses while morphing both the 3D environment (via motivated
      in-camera Steadicam sweep) and the subject's wardrobe/hair/beard/props organically.
  - Seated behind table/obstacle photos (`seated_behind_obstacle=True`, when adaptive clearance is on):
      Inserts ONE match-cut Nano Banana 3 obstacle-clearance keyframe `clear_i` (at matching
      subject scale, with Gemini 4 Neon QA audit):
        1. `obstacle_exit` (`orig_i -> clear_i`, 4s): lateral stand-up around table into open aisle
        2. `world_morph`   (`clear_i -> orig_{i+1}`, 6-8s): continuous mid-stride 3D world + look morph
  - Frozen-world tableau lock enforced across ALL scenes, Best-of-N full-MP4 QA + positive prompt
    rewriting, velocity-matched boundary trim, 0.33s photographic strobe flash + room-tone continuity,
    35mm film-grain unification, and a post-stitch Holistic Director Critic self-healing stage.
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
    PhotoAnalysis,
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
from step_through_agent.workflows.common_stages import ThresholdTransitionPlannerStage

WORKFLOW_ID = "frozen_world_walkthrough"

METADATA = WorkflowMetadata(
    id=WORKFLOW_ID,
    name="Threshold Walkthrough · Edge-Inward 3D Morph",
    tagline="Outer-edge enveloping threshold reveals · parallel character morph · obstacle-aware exits · 0.33s flash",
    description=(
        "Generalized for any photo sequence and any person: a dedicated Gemini 4 Neon Threshold "
        "Transition Planner inspects every consecutive photo pair to design a tailored walking "
        "direction, Steadicam move, outer-edge-inward enveloping destination architecture, receding "
        "threshold doorway/opening, and parallel organic character look morph. Seated photos behind "
        "tables automatically insert a match-cut Nano Banana 3 obstacle-clearance step. Verified by "
        "Best-of-N full-video QA, positive prompt rewriting, zero-drift 0.33s camera flashes, 35mm "
        "grain unification, and a post-stitch Holistic Director Critic."
    ),
    image_model="gemini-nano-banana-3",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=True,
    visible_in_ui=True,
    stages=[
        "Subject, Obstacle & Scale Analyzer (Gemini 4 Neon)",
        "Edge-Inward Threshold Transition Planner (Gemini 4 Neon)",
        "Continuous-Flow Story Director (Gemini 4 Hydrogen)",
        "Match-Cut Obstacle-Clearance Keyframes + QA (Nano Banana 3)",
        "Parallel Omni 1.2 Render + Best-of-N Full-Video QA & Positive Rewriting",
        "Zero-Drift Stitch + 0.33s Camera Flash + 35mm Grain Unification",
        "Post-Stitch Holistic Director Critic & Outlier Self-Healing (Gemini 4 Neon)",
    ],
)


def build_frozen_world_scene_graph(
    ordered_photos: list[PhotoItem],
    *,
    include_bridge: bool = True,
    photo_analyses: list[PhotoAnalysis] | None = None,
    base_duration_sec: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Adaptive Continuous Forward-Flow graph for ANY N >= 2 photos.

    Returns (required_keyframes, scene_skeletons) with exact boundary continuity:
      - When `include_bridge=True` (adaptive obstacle-clearance enabled):
          - If Photo `i` has `seated_behind_obstacle=True`:
              1 match-cut keyframe `clear_i` (`role="exit_staging"`) +
              2 scenes: `obstacle_exit` (`orig_i -> clear_i`, 4s) +
                        `world_morph` (`clear_i -> orig_{i+1}`, 6–8s adaptive).
          - Otherwise (unobstructed standing photo):
              0 extra keyframes +
              1 unbroken `world_morph` scene (`orig_i -> orig_{i+1}`, 6–8s adaptive).
      - When `include_bridge=False`:
          0 extra keyframes, (N-1) unbroken `world_morph` scenes (`orig_i -> orig_{i+1}`).
    """
    n = len(ordered_photos)
    if n < 2:
        raise ValueError("Adaptive Continuous Walkthrough requires at least 2 photos.")

    analysis_by_id = {a.photo_id: a for a in (photo_analyses or [])}
    required_keyframes: list[dict[str, Any]] = []
    scenes: list[dict[str, Any]] = []
    scene_idx = 0

    for i in range(n - 1):
        origin = ordered_photos[i]
        target = ordered_photos[i + 1]
        origin_analysis = analysis_by_id.get(origin.id)
        target_analysis = analysis_by_id.get(target.id)

        needs_obstacle_exit = bool(
            include_bridge and origin_analysis and origin_analysis.seated_behind_obstacle
        )

        # Adaptive duration: give high-complexity transitions (crowded or big scale/wardrobe jump) +2s
        scale_gap = abs(
            (origin_analysis.subject_scale_fraction if origin_analysis else 0.5)
            - (target_analysis.subject_scale_fraction if target_analysis else 0.5)
        )
        is_complex = bool(
            (origin_analysis and origin_analysis.crowded_or_occluded)
            or (target_analysis and target_analysis.crowded_or_occluded)
            or scale_gap >= 0.25
        )
        morph_duration = min(10, base_duration_sec + 2) if is_complex else base_duration_sec

        if needs_obstacle_exit:
            clear_kf_id = f"clear_{i}"
            required_keyframes.append(
                {
                    "keyframe_id": clear_kf_id,
                    "photo_id": origin.id,
                    "photo_index": i,
                    "role": "exit_staging",
                    "label": f"Photo {i + 1} Open-Aisle Clearance",
                }
            )
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "obstacle_exit",
                    "title": f"Clear Table · Photo {i + 1}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": origin.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": clear_kf_id,
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 1} Open Aisle",
                    "still_world_lock": True,
                    "recommended_duration_sec": 4,
                }
            )
            scene_idx += 1

            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_morph",
                    "title": f"Flow {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": clear_kf_id,
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 1} Open Aisle",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": True,
                    "recommended_duration_sec": morph_duration,
                }
            )
            scene_idx += 1
        else:
            scenes.append(
                {
                    "pair_index": scene_idx,
                    "scene_type": "world_morph",
                    "title": f"Flow {i + 1} → {i + 2}",
                    "origin_photo_id": origin.id,
                    "target_photo_id": target.id,
                    "start_keyframe_id": f"orig_{i}",
                    "end_keyframe_id": f"orig_{i + 1}",
                    "start_frame_label": f"Photo {i + 1}",
                    "end_frame_label": f"Photo {i + 2}",
                    "still_world_lock": True,
                    "recommended_duration_sec": morph_duration,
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
        ordered,
        include_bridge=project.config.include_world_dissolve_bridge,
        photo_analyses=project.subject_profile.photos,
        base_duration_sec=project.config.clip_duration_sec,
    )

    director_input = json.dumps(
        {
            "workflow_id": WORKFLOW_ID,
            "target_aspect_ratio": project.config.aspect_ratio,
            "clip_duration_sec": project.config.clip_duration_sec,
            "style_prompt": project.config.style_prompt,
            "subject_profile": project.subject_profile.model_dump(mode="json"),
            "threshold_plan": (
                project.threshold_plan.model_dump(mode="json")
                if project.threshold_plan
                else None
            ),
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
                else "the empty chair and background behind their seat"
            )
            exit_path = (
                analysis.exit_path_description
                if analysis and analysis.exit_path_description
                else "the open aisle beside the table"
            )
            default_edit = (
                f"Show {subject} having risen from their seat and stepped laterally into "
                f"{exit_path} at matching camera scale, mid-stride facing forward. Reconstruct "
                f"{behind} cleanly as unoccupied while every bystander stays completely frozen."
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

    # Affirmative frozen-tableau + grounded 35mm realism guardrail (enforced on ALL scenes)
    affirmative_tableau_guard = (
        "Every bystander in both the opening and arriving scenes holds a crisp, completely "
        "motionless living-photograph tableau pose from frame one through the final frame, "
        "rendered in grounded 35mm natural-light documentary realism."
    )

    plan_by_idx = {p.pair_index: p for p in plan.pair_plans}
    bp_by_pair = (
        {(bp.origin_photo_id, bp.target_photo_id): bp for bp in project.threshold_plan.blueprints}
        if project.threshold_plan
        else {}
    )
    final_scenes: list[PairPlan] = []
    for sk in scene_skeletons:
        idx = sk["pair_index"]
        ex = plan_by_idx.get(idx)
        rec_dur = sk.get("recommended_duration_sec") or project.config.clip_duration_sec
        if ex:
            ex.scene_type = sk["scene_type"]
            ex.origin_photo_id = sk["origin_photo_id"]
            ex.target_photo_id = sk["target_photo_id"]
            ex.start_keyframe_id = sk["start_keyframe_id"]
            ex.end_keyframe_id = sk["end_keyframe_id"]
            ex.start_frame_label = sk["start_frame_label"]
            ex.end_frame_label = sk["end_frame_label"]
            ex.still_world_lock = True
            ex.recommended_duration_sec = ex.recommended_duration_sec or rec_dur
            ex.title = ex.title or sk["title"]
            if "tableau" not in ex.video_prompt.lower():
                ex.video_prompt = f"{ex.video_prompt} {affirmative_tableau_guard}"
            final_scenes.append(ex)
        else:
            origin_analysis = analysis_by_id.get(sk["origin_photo_id"])
            target_analysis = analysis_by_id.get(sk["target_photo_id"])
            exit_path = (
                origin_analysis.exit_path_description
                if origin_analysis and origin_analysis.exit_path_description
                else "the open walkway beside the furniture"
            )
            entry_path = (
                target_analysis.entry_path_description
                if target_analysis and target_analysis.entry_path_description
                else "the open foreground path into their destination spot"
            )
            if sk["scene_type"] == "obstacle_exit":
                vp = (
                    f"{subject} smoothly unfreezes, pushes their chair back, and steps laterally "
                    f"along {exit_path} into the clear open aisle, accelerating into a steady "
                    "forward stride right through the final frame as a smooth Steadicam glides "
                    f"with them. {affirmative_tableau_guard} Subtle chair scrape, footsteps, and steady room tone."
                )
            else:
                bp = bp_by_pair.get((sk["origin_photo_id"], sk["target_photo_id"]))
                if bp is not None:
                    vp = (
                        f"Use the first image as the starting frame and the second image as the "
                        f"final frame. {subject} walks smoothly ({bp.walk_direction.replace('_', ' ')}) "
                        f"tracked by a {bp.camera_move}. As they stride forward, {bp.enveloping_elements} "
                        f"naturally envelop the frame from the outer edges inward, turning the origin "
                        f"scene into the receding view through {bp.threshold_opening_motif} behind "
                        f"the walking subject as they step seamlessly across the threshold into the "
                        f"new space. In parallel as they cross the threshold, {bp.parallel_character_morph_beats}. "
                        f"{affirmative_tableau_guard} Continuous footsteps and smoothly blending ambient room tone."
                    )
                else:
                    vp = (
                        f"Use the first image as the starting frame and the second image as the "
                        f"final frame. {subject} strides smoothly along {entry_path} tracked by a "
                        "steady Steadicam. The architecture, walls, floor, and lighting of the "
                        "destination environment naturally envelop the frame from the outer edges "
                        "inward, turning the origin scene into the receding view through an open "
                        "doorway behind the walking subject as they step across the threshold into "
                        "the new space while their clothing, hair, and props morph organically in "
                        f"natural light into their exact final pose. {affirmative_tableau_guard} "
                        "Continuous footsteps and smoothly blending ambient room tone."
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
                    still_world_lock=True,
                    recommended_duration_sec=rec_dur,
                    origin_motion=f"{subject} moves continuously forward along the open path.",
                    transition_action=vp,
                    target_arrival="Arrives smoothly in the exact final frame.",
                    video_prompt=vp,
                )
            )
    plan.pair_plans = final_scenes
    return plan


class FrozenWorldStoryDirectorStage(BaseAgent):
    """ADK Stage: Plan adaptive continuous forward-flow storyboard with Gemini 4 Hydrogen."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        expected_kfs, expected_scenes = build_frozen_world_scene_graph(
            sorted(project.photos, key=lambda p: p.order_index),
            include_bridge=project.config.include_world_dissolve_bridge,
            photo_analyses=project.subject_profile.photos if project.subject_profile else None,
            base_duration_sec=project.config.clip_duration_sec,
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
                f"Resuming saved adaptive walkthrough storyboard "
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
            f"Directing adaptive continuous-flow storyboard with {settings.director_model}...",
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
            f"Adaptive storyboard ready: {len(plan.keyframe_specs)} obstacle-clearance keyframe(s) "
            f"& {len(plan.pair_plans)} parallel scenes planned."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class NanoBanana3KeyframeStage(BaseAgent):
    """ADK Stage: Generate match-cut obstacle-clearance keyframes (when needed) on Nano Banana 3."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        assert project.storyboard is not None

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

        if project.storyboard.keyframe_specs:
            project.status = "preparing_frames"
            await save_and_notify(
                ctx,
                project,
                storage,
                callback,
                f"Generating {len(project.storyboard.keyframe_specs)} match-cut clearance keyframe(s) in parallel on {settings.nano_banana_3_model}...",
            )
            sem = asyncio.Semaphore(settings.max_parallel_clips)

            async def _render_kf(kf: KeyframeSpec) -> None:
                target_photo = photo_by_id[kf.photo_id]
                out_key = f"projects/{project.id}/keyframes/{kf.keyframe_id}.jpg"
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
                            subject_scale_fraction=(
                                target_analysis.subject_scale_fraction if target_analysis else 0.5
                            ),
                            aspect_ratio=project.config.aspect_ratio,
                            enable_qa=project.config.enable_visual_qa,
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

        msg = (
            f"All {len(project.storyboard.keyframe_specs)} Nano Banana 3 clearance keyframe(s) audited & ready."
            if project.storyboard.keyframe_specs
            else "All photos unobstructed — proceeding directly to unbroken continuous shots."
        )
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


FROZEN_WORLD_WORKFLOW = create_workflow_from_template(
    metadata=METADATA,
    planner_stage_factory=lambda: ThresholdTransitionPlannerStage(
        name="threshold_transition_planner"
    ),
    director_stage_factory=lambda: FrozenWorldStoryDirectorStage(name="frozen_world_story_director"),
    keyframe_stage_factory=lambda: NanoBanana3KeyframeStage(name="nano_banana_3_keyframes"),
    agent_name="frozen_world_walkthrough_pipeline",
)
