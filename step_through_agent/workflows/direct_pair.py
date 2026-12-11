"""Built-in Workflow 1: Direct Pair Transitions (original parallel first-to-last-frame flow)."""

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
from step_through_agent.prompts import TRANSITION_DIRECTOR_PROMPT
from step_through_agent.schemas import (
    FramePrepDecision,
    PairPlan,
    PairProgress,
    ProjectState,
    StoryboardPlan,
    WorkflowMetadata,
)
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.image_prep import (
    aspect_ratio_delta,
    prepare_frame_with_nano_banana,
    select_nano_banana_tier,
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

WORKFLOW_ID = "direct_pair_transition"

METADATA = WorkflowMetadata(
    id=WORKFLOW_ID,
    name="Direct Pair Transitions",
    tagline="Fast parallel 1-clip-per-pair animation",
    description=(
        "Animates the pinned person directly from each origin photo to the next target photo "
        "in parallel using Nano Banana 2.1 (escalating to Nano Banana Pro when needed) and "
        "Omni 1.2 Flash."
    ),
    image_model="gemini-nano-banana-2.1 / gemini-3-pro-image",
    video_model="gemini-omni-1.2-flash",
    supports_multi_scene=False,
    visible_in_ui=False,
    stages=[
        "Subject Analyzer (Gemini 4 Neon)",
        "Transition Director (Gemini 4 Hydrogen)",
        "Frame Prep (Nano Banana 2.1 / Pro)",
        "Parallel Clip Gen (Omni 1.2 + Visual QA)",
        "FFmpeg Stitch + Audio Crossfade",
    ],
)


async def _direct_storyboard(project: ProjectState, settings: Settings) -> StoryboardPlan:
    assert project.subject_profile is not None
    client = create_genai_client(settings)
    ordered = sorted(project.photos, key=lambda p: p.order_index)

    photo_meta = []
    analysis_by_id = {a.photo_id: a for a in project.subject_profile.photos}
    for photo in ordered:
        analysis = analysis_by_id.get(photo.id)
        delta = aspect_ratio_delta(photo.width, photo.height, project.config.aspect_ratio)
        rec_tier, rec_reason = select_nano_banana_tier(
            width=photo.width,
            height=photo.height,
            target_aspect=project.config.aspect_ratio,
            mode=project.config.nano_banana_mode,
            crowded_or_occluded=analysis.crowded_or_occluded if analysis else False,
            tolerance=settings.aspect_ratio_tolerance,
        )
        photo_meta.append(
            {
                "photo_id": photo.id,
                "order_index": photo.order_index,
                "width": photo.width,
                "height": photo.height,
                "aspect_delta": round(delta, 4),
                "recommended_tier": rec_tier,
                "recommended_reason": rec_reason,
            }
        )

    director_input = json.dumps(
        {
            "target_aspect_ratio": project.config.aspect_ratio,
            "clip_duration_sec": project.config.clip_duration_sec,
            "nano_banana_mode": project.config.nano_banana_mode,
            "style_prompt": project.config.style_prompt,
            "subject_profile": project.subject_profile.model_dump(mode="json"),
            "photo_dimensions": photo_meta,
        },
        indent=2,
    )

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.director_model,
            contents=director_input,
            config=types.GenerateContentConfig(
                system_instruction=TRANSITION_DIRECTOR_PROMPT,
                response_mime_type="application/json",
                response_schema=StoryboardPlan,
                temperature=0.4,
            ),
        )

    resp = await run_with_retry(_call, attempts=3, label="gemini4_direct_director")
    plan = StoryboardPlan.model_validate_json(resp.text)
    plan.workflow_id = WORKFLOW_ID

    expected_pairs = len(ordered) - 1
    normalized_plans: list[PairPlan] = []
    for idx in range(expected_pairs):
        origin = ordered[idx]
        target = ordered[idx + 1]
        existing = next((p for p in plan.pair_plans if p.pair_index == idx), None)
        if existing:
            existing.origin_photo_id = origin.id
            existing.target_photo_id = target.id
            existing.scene_type = "direct_transition"
            existing.title = existing.title or f"Photo {idx + 1} → {idx + 2}"
            existing.start_frame_label = f"Photo {idx + 1}"
            existing.end_frame_label = f"Photo {idx + 2}"
            normalized_plans.append(existing)
        else:
            normalized_plans.append(
                PairPlan(
                    pair_index=idx,
                    scene_type="direct_transition",
                    title=f"Photo {idx + 1} → {idx + 2}",
                    origin_photo_id=origin.id,
                    target_photo_id=target.id,
                    start_frame_label=f"Photo {idx + 1}",
                    end_frame_label=f"Photo {idx + 2}",
                    origin_motion="The subject smiles and shifts naturally in the origin scene.",
                    transition_action="The camera glides forward as the subject steps smoothly into the next scene.",
                    target_arrival="The subject settles naturally into the exact pose of the target photo.",
                    video_prompt=(
                        f"Animate {project.subject_profile.subject_name} ({project.subject_profile.identity_summary}) "
                        "moving naturally from the origin setting into the target setting, ending cleanly on the final frame."
                    ),
                )
            )
    plan.pair_plans = normalized_plans

    decision_by_id = {d.photo_id: d for d in plan.frame_decisions}
    final_decisions: list[FramePrepDecision] = []
    for meta in photo_meta:
        pid = meta["photo_id"]
        d = decision_by_id.get(pid)
        rec_tier = meta["recommended_tier"]
        if rec_tier == "none":
            final_decisions.append(
                FramePrepDecision(
                    photo_id=pid,
                    needs_framing=False,
                    tier="none",
                    reason=meta["recommended_reason"],
                )
            )
        else:
            chosen_tier = (
                "nano_banana_pro"
                if project.config.nano_banana_mode == "pro"
                else (d.tier if d and d.tier != "none" else rec_tier)
            )
            final_decisions.append(
                FramePrepDecision(
                    photo_id=pid,
                    needs_framing=True,
                    tier=chosen_tier,
                    reason=(d.reason if d and d.reason else meta["recommended_reason"]),
                    outpaint_prompt=(d.outpaint_prompt if d else ""),
                )
            )
    plan.frame_decisions = final_decisions
    return plan


class DirectTransitionDirectorStage(BaseAgent):
    """ADK Stage: Plan 1-to-1 pair choreography & Nano Banana 2.1/Pro routing."""

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        project.status = "directing"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Directing {len(project.photos) - 1} direct pair transitions with {settings.director_model}...",
        )
        plan = await _direct_storyboard(project, settings)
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
        msg = f"Storyboard ready: {len(plan.pair_plans)} direct transitions planned."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class DirectFramePrepStage(BaseAgent):
    """ADK Stage: Harmonize keyframes in parallel with Nano Banana 2.1 / Pro when needed."""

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
            "Harmonizing keyframes with Nano Banana 2.1 / Pro (only when aspect ratio differs)...",
        )

        decisions = {d.photo_id: d for d in project.storyboard.frame_decisions}
        sem = asyncio.Semaphore(settings.max_parallel_clips)

        async def _prep_one(photo_idx: int) -> None:
            photo = project.photos[photo_idx]
            decision = decisions.get(photo.id)
            tier = decision.tier if decision else "none"
            raw_bytes = storage.read_bytes(photo.storage_key)
            if tier == "none":
                photo.prepared_storage_key = photo.storage_key
                photo.prepared_model_used = None
                return
            async with sem:
                prepared_bytes, model_used = await prepare_frame_with_nano_banana(
                    image_bytes=raw_bytes,
                    target_aspect=project.config.aspect_ratio,
                    tier=tier,
                    outpaint_prompt=decision.outpaint_prompt if decision else "",
                    settings=settings,
                )
            key = f"projects/{project.id}/prepared/{photo.id}.jpg"
            storage.write_bytes(key, prepared_bytes, content_type="image/jpeg")
            photo.prepared_storage_key = key
            photo.prepared_model_used = model_used

        await asyncio.gather(*(_prep_one(i) for i in range(len(project.photos))))

        photo_by_id = {p.id: p for p in project.photos}
        for pair in project.pairs:
            origin = photo_by_id[pair.origin_photo_id]
            target = photo_by_id[pair.target_photo_id]
            pair.start_frame_key = origin.prepared_storage_key or origin.storage_key
            pair.end_frame_key = target.prepared_storage_key or target.storage_key
            models = {m for m in (origin.prepared_model_used, target.prepared_model_used) if m}
            pair.nano_banana_model = ", ".join(sorted(models)) if models else "original (exact match)"

        msg = "All shared keyframes prepared and locked for seamless stitching."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


def build_direct_pair_agent() -> SequentialAgent:
    return SequentialAgent(
        name="step_through_pipeline",
        description=METADATA.description,
        sub_agents=[
            SubjectAnalyzerStage(name="subject_analyzer"),
            DirectTransitionDirectorStage(name="direct_transition_director"),
            DirectFramePrepStage(name="direct_frame_prep"),
            ParallelSceneClipGeneratorStage(name="parallel_clip_generator"),
            VideoStitcherStage(name="video_stitcher"),
        ],
    )


DIRECT_PAIR_WORKFLOW = WorkflowSpec(
    metadata=METADATA,
    build_agent=build_direct_pair_agent,
)
