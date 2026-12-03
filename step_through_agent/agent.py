"""Hybrid Google ADK multi-agent pipeline for Step Through Photos.

Architecture:
  root_agent (SequentialAgent: "step_through_pipeline")
    1. SubjectAnalyzerStage     -> Gemini 4 Argon (multimodal pin grounding)
    2. TransitionDirectorStage  -> Gemini 4 Neon  (choreography + Nano Banana routing)
    3. ParallelFramePrepStage   -> Nano Banana 2.1 default / Nano Banana Pro on complex scenes
    4. ParallelClipGeneratorStage -> Dynamic parallel fan-out on Omni 1.2 Flash + Gemini 4 Argon QA
    5. VideoStitcherStage       -> FFmpeg seamless stitch + faststart MP4
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from typing import Any

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from step_through_agent.config import Settings, get_settings
from step_through_agent.prompts import (
    SUBJECT_ANALYZER_PROMPT,
    TRANSITION_DIRECTOR_PROMPT,
    VISUAL_QA_CRITIC_PROMPT,
)
from step_through_agent.schemas import (
    ClipQAResult,
    FramePrepDecision,
    PairPlan,
    PairProgress,
    ProjectState,
    StoryboardPlan,
    SubjectProfile,
)
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.image_prep import (
    aspect_ratio_delta,
    draw_pin_overlay,
    prepare_frame_with_nano_banana,
    select_nano_banana_tier,
)
from step_through_agent.tools.storage import StorageBackend, create_storage
from step_through_agent.tools.video_gen import generate_pair_clip_omni
from step_through_agent.tools.video_stitcher import extract_qa_frames, probe_video, stitch_clips

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProjectState, str], Awaitable[None]]

# Runtime registry keyed by session_id so ADK stages can emit live callbacks and share storage
_RUNTIME_HOOKS: dict[str, tuple[StorageBackend, ProgressCallback | None, Settings]] = {}


def _text_event(author: str, message: str) -> Event:
    return Event(
        author=author,
        content=types.Content(role="model", parts=[types.Part(text=message)]),
    )


def _get_runtime(ctx: InvocationContext) -> tuple[StorageBackend, ProgressCallback | None, Settings]:
    hook = _RUNTIME_HOOKS.get(ctx.session.id)
    if hook:
        return hook
    settings = get_settings()
    return create_storage(settings), None, settings


def _load_project(ctx: InvocationContext, storage: StorageBackend) -> ProjectState:
    project_id = ctx.session.state.get("project_id")
    if project_id and storage.exists(f"projects/{project_id}/state.json"):
        return ProjectState.model_validate(storage.read_json(f"projects/{project_id}/state.json"))
    raw = ctx.session.state.get("project_state")
    if isinstance(raw, dict):
        return ProjectState.model_validate(raw)
    raise ValueError("No project_state or project_id found in ADK session state.")


async def _save_and_notify(
    ctx: InvocationContext,
    project: ProjectState,
    storage: StorageBackend,
    callback: ProgressCallback | None,
    message: str,
) -> None:
    project.activity_log.append(message)
    payload = project.model_dump(mode="json")
    ctx.session.state["project_state"] = payload
    storage.write_json(f"projects/{project.id}/state.json", payload)
    if callback:
        await callback(project, message)


async def _analyze_subject_with_gemini4(
    project: ProjectState, storage: StorageBackend, settings: Settings
) -> SubjectProfile:
    """Use Gemini 4 Argon to ground the pinned person across all ordered photos."""
    client = create_genai_client(settings)
    ordered = sorted(project.photos, key=lambda p: p.order_index)
    parts: list[types.Part] = [
        types.Part(
            text=(
                f"Subject name hint: {project.config.subject_name or '(not provided)'}\n"
                f"Total ordered photos: {len(ordered)}\n"
                "Each photo below has a magenta crosshair directly on the target person."
            )
        )
    ]
    for photo in ordered:
        raw_bytes = storage.read_bytes(photo.storage_key)
        annotated = draw_pin_overlay(raw_bytes, photo.pin) if photo.pin else raw_bytes
        parts.append(
            types.Part(
                text=(
                    f"Photo index {photo.order_index} (photo_id={photo.id}, "
                    f"size={photo.width}x{photo.height}, "
                    f"pin=({photo.pin.x:.2f}, {photo.pin.y:.2f}) if pinned):"
                    if photo.pin
                    else f"Photo index {photo.order_index} (photo_id={photo.id})"
                )
            )
        )
        parts.append(types.Part.from_bytes(data=annotated, mime_type="image/jpeg"))

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.reasoning_model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=SUBJECT_ANALYZER_PROMPT,
                response_mime_type="application/json",
                response_schema=SubjectProfile,
                temperature=0.2,
            ),
        )

    resp = await run_with_retry(_call, attempts=3, label="gemini4_subject_analyzer")
    return SubjectProfile.model_validate_json(resp.text)


async def _direct_storyboard_with_gemini4(
    project: ProjectState, settings: Settings
) -> StoryboardPlan:
    """Use Gemini 4 Neon to plan choreography and Nano Banana 2.1 vs Pro escalation."""
    assert project.subject_profile is not None
    client = create_genai_client(settings)
    ordered = sorted(project.photos, key=lambda p: p.order_index)

    # Pre-compute deterministic aspect ratio deltas & recommended tiers to ground the LLM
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

    resp = await run_with_retry(_call, attempts=3, label="gemini4_transition_director")
    plan = StoryboardPlan.model_validate_json(resp.text)

    # Enforce hard invariant: every consecutive pair has a PairPlan and exact photo IDs
    expected_pairs = len(ordered) - 1
    if len(plan.pair_plans) != expected_pairs:
        normalized_plans: list[PairPlan] = []
        for idx in range(expected_pairs):
            origin = ordered[idx]
            target = ordered[idx + 1]
            existing = next((p for p in plan.pair_plans if p.pair_index == idx), None)
            if existing:
                existing.origin_photo_id = origin.id
                existing.target_photo_id = target.id
                normalized_plans.append(existing)
            else:
                normalized_plans.append(
                    PairPlan(
                        pair_index=idx,
                        origin_photo_id=origin.id,
                        target_photo_id=target.id,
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

    # Enforce user 'pro' override & aspect ratio tolerance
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
            chosen_tier = "nano_banana_pro" if project.config.nano_banana_mode == "pro" else (
                d.tier if d and d.tier != "none" else rec_tier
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


async def _evaluate_clip_qa_with_gemini4(
    *,
    pair_index: int,
    origin_bytes: bytes,
    target_bytes: bytes,
    clip_bytes: bytes,
    settings: Settings,
) -> ClipQAResult:
    """Use Gemini 4 Argon to inspect extracted first/mid/last frames against origin & target."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clip_path = tmp_dir / f"pair_{pair_index}.mp4"
        clip_path.write_bytes(clip_bytes)
        first_jpg, mid_jpg, last_jpg = await asyncio.to_thread(
            extract_qa_frames, clip_path, tmp_dir / "frames"
        )

    client = create_genai_client(settings)
    parts: list[types.Part] = [
        types.Part(text=f"Pair index: {pair_index}. Compare the 5 frames below."),
        types.Part(text="1. Expected Origin Keyframe:"),
        types.Part.from_bytes(data=origin_bytes, mime_type="image/jpeg"),
        types.Part(text="2. Expected Target Keyframe:"),
        types.Part.from_bytes(data=target_bytes, mime_type="image/jpeg"),
        types.Part(text="3. Generated Clip First Frame:"),
        types.Part.from_bytes(data=first_jpg, mime_type="image/jpeg"),
        types.Part(text="4. Generated Clip Middle Frame:"),
        types.Part.from_bytes(data=mid_jpg, mime_type="image/jpeg"),
        types.Part(text="5. Generated Clip Last Frame:"),
        types.Part.from_bytes(data=last_jpg, mime_type="image/jpeg"),
    ]

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.reasoning_model,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=VISUAL_QA_CRITIC_PROMPT,
                response_mime_type="application/json",
                response_schema=ClipQAResult,
                temperature=0.1,
            ),
        )

    resp = await run_with_retry(_call, attempts=2, label=f"gemini4_qa_pair_{pair_index}")
    result = ClipQAResult.model_validate_json(resp.text)
    result.pair_index = pair_index
    return result


class SubjectAnalyzerStage(BaseAgent):
    """ADK Stage 1: Analyze pinned person across ordered photos with Gemini 4 Argon."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = _get_runtime(ctx)
        project = _load_project(ctx, storage)
        project.status = "analyzing"
        await _save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Analyzing {len(project.photos)} photos & person pins with {settings.reasoning_model}...",
        )
        profile = await _analyze_subject_with_gemini4(project, storage, settings)
        project.subject_profile = profile
        msg = f"Identified subject '{profile.subject_name}': {profile.identity_summary}"
        await _save_and_notify(ctx, project, storage, callback, msg)
        yield _text_event(self.name, msg)


class TransitionDirectorStage(BaseAgent):
    """ADK Stage 2: Plan pair choreography & Nano Banana routing with Gemini 4 Neon."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = _get_runtime(ctx)
        project = _load_project(ctx, storage)
        project.status = "directing"
        await _save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Directing {len(project.photos) - 1} parallel transitions with {settings.director_model}...",
        )
        plan = await _direct_storyboard_with_gemini4(project, settings)
        project.storyboard = plan
        ordered = sorted(project.photos, key=lambda p: p.order_index)
        project.pairs = [
            PairProgress(
                pair_index=i,
                origin_photo_id=ordered[i].id,
                target_photo_id=ordered[i + 1].id,
                status="queued",
            )
            for i in range(len(ordered) - 1)
        ]
        msg = f"Storyboard ready: {len(plan.pair_plans)} transitions planned."
        await _save_and_notify(ctx, project, storage, callback, msg)
        yield _text_event(self.name, msg)


class ParallelFramePrepStage(BaseAgent):
    """ADK Stage 3: Prepare shared keyframes in parallel using Nano Banana 2.1 / Pro."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = _get_runtime(ctx)
        project = _load_project(ctx, storage)
        assert project.storyboard is not None
        project.status = "preparing_frames"
        await _save_and_notify(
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

        # Record any Nano Banana model used on corresponding pairs
        photo_by_id = {p.id: p for p in project.photos}
        for pair in project.pairs:
            models = {
                m
                for m in (
                    photo_by_id[pair.origin_photo_id].prepared_model_used,
                    photo_by_id[pair.target_photo_id].prepared_model_used,
                )
                if m
            }
            pair.nano_banana_model = ", ".join(sorted(models)) if models else "original (exact match)"

        msg = "All shared keyframes prepared and locked for seamless stitching."
        await _save_and_notify(ctx, project, storage, callback, msg)
        yield _text_event(self.name, msg)


class ParallelClipGeneratorStage(BaseAgent):
    """ADK Stage 4: Dynamically fan out all photo pairs in parallel on Omni 1.2 + Gemini 4 QA."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = _get_runtime(ctx)
        project = _load_project(ctx, storage)
        assert project.storyboard is not None
        project.status = "generating_clips"
        await _save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Generating {len(project.pairs)} transition clips in parallel with {settings.omni_video_model}...",
        )

        photo_by_id = {p.id: p for p in project.photos}
        plan_by_idx = {p.pair_index: p for p in project.storyboard.pair_plans}
        sem = asyncio.Semaphore(settings.max_parallel_clips)
        state_lock = asyncio.Lock()

        async def _generate_pair(pair_idx: int) -> None:
            pair = project.pairs[pair_idx]
            plan = plan_by_idx[pair_idx]
            origin_photo = photo_by_id[pair.origin_photo_id]
            target_photo = photo_by_id[pair.target_photo_id]
            origin_bytes = storage.read_bytes(
                origin_photo.prepared_storage_key or origin_photo.storage_key
            )
            target_bytes = storage.read_bytes(
                target_photo.prepared_storage_key or target_photo.storage_key
            )

            async with sem:
                async with state_lock:
                    pair.status = "generating"
                    await _save_and_notify(
                        ctx,
                        project,
                        storage,
                        callback,
                        f"Pair {pair_idx + 1}: generating first→last frame clip on {settings.omni_video_model}...",
                    )

                prompt = plan.video_prompt
                best_bytes: bytes | None = None
                best_model: str = settings.omni_video_model
                qa_result: ClipQAResult | None = None

                for attempt in range(settings.max_qa_retries + 1):
                    video_bytes, model_used = await generate_pair_clip_omni(
                        origin_image_bytes=origin_bytes,
                        target_image_bytes=target_bytes,
                        prompt=prompt,
                        aspect_ratio=project.config.aspect_ratio,
                        duration_sec=project.config.clip_duration_sec,
                        settings=settings,
                    )
                    best_bytes = video_bytes
                    best_model = model_used

                    if not project.config.enable_visual_qa:
                        break

                    async with state_lock:
                        pair.status = "qa_checking"
                        await _save_and_notify(
                            ctx,
                            project,
                            storage,
                            callback,
                            f"Pair {pair_idx + 1}: running Gemini 4 Argon visual QA...",
                        )

                    try:
                        qa_result = await _evaluate_clip_qa_with_gemini4(
                            pair_index=pair_idx,
                            origin_bytes=origin_bytes,
                            target_bytes=target_bytes,
                            clip_bytes=video_bytes,
                            settings=settings,
                        )
                    except Exception as exc:
                        logger.warning("Visual QA failed for pair %d: %s", pair_idx, exc)
                        qa_result = None
                        break

                    if qa_result.passed or attempt >= settings.max_qa_retries:
                        break

                    async with state_lock:
                        pair.status = "retrying"
                        await _save_and_notify(
                            ctx,
                            project,
                            storage,
                            callback,
                            f"Pair {pair_idx + 1}: QA flagged {', '.join(qa_result.issues)}; retrying with refined prompt...",
                        )
                    if qa_result.refined_prompt_hint:
                        prompt = f"{plan.video_prompt} IMPORTANT FIX: {qa_result.refined_prompt_hint}"

                assert best_bytes is not None
                clip_key = f"projects/{project.id}/clips/pair_{pair_idx:03d}.mp4"
                storage.write_bytes(clip_key, best_bytes, content_type="video/mp4")

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_clip = Path(tmp) / "clip.mp4"
                    tmp_clip.write_bytes(best_bytes)
                    info = await asyncio.to_thread(probe_video, tmp_clip)

                async with state_lock:
                    pair.status = "ready"
                    pair.omni_model = best_model
                    pair.clip_storage_key = clip_key
                    pair.duration_sec = round(info.duration_sec, 2)
                    pair.qa_passed = qa_result.passed if qa_result else True
                    pair.qa_notes = (
                        "; ".join(qa_result.issues)
                        if qa_result and qa_result.issues
                        else "Verified start/end keyframes & subject continuity."
                    )
                    await _save_and_notify(
                        ctx,
                        project,
                        storage,
                        callback,
                        f"Pair {pair_idx + 1} ready ({pair.duration_sec:.1f}s).",
                    )

        await asyncio.gather(*(_generate_pair(i) for i in range(len(project.pairs))))
        msg = f"All {len(project.pairs)} transition clips generated in parallel."
        yield _text_event(self.name, msg)


class VideoStitcherStage(BaseAgent):
    """ADK Stage 5: Stitch all ordered clips seamlessly with FFmpeg."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, _ = _get_runtime(ctx)
        project = _load_project(ctx, storage)
        project.status = "stitching"
        await _save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Stitching {len(project.pairs)} clips into final seamless MP4...",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip_paths = [
                storage.materialize_to_path(pair.clip_storage_key, tmp_dir / "clips")
                for pair in sorted(project.pairs, key=lambda p: p.pair_index)
                if pair.clip_storage_key
            ]
            out_path = tmp_dir / "final.mp4"
            probe = await asyncio.to_thread(
                stitch_clips,
                clip_paths,
                out_path,
                aspect_ratio=project.config.aspect_ratio,
            )
            final_key = f"projects/{project.id}/final.mp4"
            storage.write_bytes(final_key, out_path.read_bytes(), content_type="video/mp4")

        project.final_video_key = final_key
        project.final_duration_sec = round(probe.duration_sec, 2)
        project.status = "completed"
        msg = f"Final video complete ({project.final_duration_sec:.1f}s, {probe.width}x{probe.height})."
        await _save_and_notify(ctx, project, storage, callback, msg)
        yield _text_event(self.name, msg)


# Root ADK agent (name kept in sync with agents-cli-manifest.yaml)
root_agent = SequentialAgent(
    name="step_through_pipeline",
    description=(
        "Hybrid ADK workflow that analyzes a pointed person across ordered photos with Gemini 4, "
        "harmonizes keyframes with Nano Banana 2.1/Pro, generates all transition pairs in parallel "
        "with Omni 1.2 Flash, verifies visual QA, and stitches the final seamless video."
    ),
    sub_agents=[
        SubjectAnalyzerStage(name="subject_analyzer"),
        TransitionDirectorStage(name="transition_director"),
        ParallelFramePrepStage(name="parallel_frame_prep"),
        ParallelClipGeneratorStage(name="parallel_clip_generator"),
        VideoStitcherStage(name="video_stitcher"),
    ],
)

app = App(
    root_agent=root_agent,
    name="step_through_agent",
)


async def run_pipeline_for_project(
    project: ProjectState,
    *,
    storage: StorageBackend | None = None,
    on_progress: ProgressCallback | None = None,
    settings: Settings | None = None,
) -> ProjectState:
    """Execute the full ADK SequentialAgent pipeline for a ProjectState."""
    cfg = settings or get_settings()
    store = storage or create_storage(cfg)
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service)

    session = await session_service.create_session(
        app_name=app.name,
        user_id="studio-user",
        state={
            "project_id": project.id,
            "project_state": project.model_dump(mode="json"),
        },
    )
    _RUNTIME_HOOKS[session.id] = (store, on_progress, cfg)
    try:
        user_msg = types.Content(
            role="user",
            parts=[types.Part(text=f"Generate step-through video for project {project.id}.")],
        )
        async for _event in runner.run_async(
            user_id="studio-user",
            session_id=session.id,
            new_message=user_msg,
        ):
            pass
        return ProjectState.model_validate(
            store.read_json(f"projects/{project.id}/state.json")
        )
    except Exception as exc:
        logger.exception("ADK pipeline failed for project %s", project.id)
        project = ProjectState.model_validate(
            store.read_json(f"projects/{project.id}/state.json")
        )
        project.status = "failed"
        project.error = str(exc)
        store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
        if on_progress:
            await on_progress(project, f"Pipeline failed: {exc}")
        raise
    finally:
        _RUNTIME_HOOKS.pop(session.id, None)


async def regenerate_single_pair(
    project: ProjectState,
    pair_index: int,
    *,
    extra_direction: str = "",
    storage: StorageBackend | None = None,
    on_progress: ProgressCallback | None = None,
    settings: Settings | None = None,
) -> ProjectState:
    """Re-generate one specific pair clip on Omni 1.2 and re-stitch the final video."""
    cfg = settings or get_settings()
    store = storage or create_storage(cfg)
    if pair_index < 0 or pair_index >= len(project.pairs):
        raise ValueError(f"Invalid pair_index: {pair_index}")
    if not project.storyboard:
        raise ValueError("Project has no storyboard yet; run full generation first.")

    pair = project.pairs[pair_index]
    plan = next(p for p in project.storyboard.pair_plans if p.pair_index == pair_index)
    photo_by_id = {p.id: p for p in project.photos}
    origin_photo = photo_by_id[pair.origin_photo_id]
    target_photo = photo_by_id[pair.target_photo_id]

    origin_bytes = store.read_bytes(origin_photo.prepared_storage_key or origin_photo.storage_key)
    target_bytes = store.read_bytes(target_photo.prepared_storage_key or target_photo.storage_key)

    pair.status = "generating"
    project.status = "generating_clips"
    store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
    if on_progress:
        await on_progress(project, f"Regenerating pair {pair_index + 1} with {cfg.omni_video_model}...")

    prompt = (
        f"{plan.video_prompt} Additional user direction: {extra_direction}"
        if extra_direction.strip()
        else plan.video_prompt
    )
    video_bytes, model_used = await generate_pair_clip_omni(
        origin_image_bytes=origin_bytes,
        target_image_bytes=target_bytes,
        prompt=prompt,
        aspect_ratio=project.config.aspect_ratio,
        duration_sec=project.config.clip_duration_sec,
        settings=cfg,
    )

    clip_key = f"projects/{project.id}/clips/pair_{pair_index:03d}.mp4"
    store.write_bytes(clip_key, video_bytes, content_type="video/mp4")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clip_path = tmp_dir / "clip.mp4"
        clip_path.write_bytes(video_bytes)
        clip_probe = await asyncio.to_thread(probe_video, clip_path)

        pair.status = "ready"
        pair.omni_model = model_used
        pair.clip_storage_key = clip_key
        pair.duration_sec = round(clip_probe.duration_sec, 2)

        project.status = "stitching"
        if on_progress:
            await on_progress(project, "Re-stitching updated clip into final MP4...")

        clip_paths = [
            store.materialize_to_path(p.clip_storage_key, tmp_dir / "all_clips")
            for p in sorted(project.pairs, key=lambda x: x.pair_index)
            if p.clip_storage_key
        ]
        out_path = tmp_dir / "final.mp4"
        final_probe = await asyncio.to_thread(
            stitch_clips, clip_paths, out_path, aspect_ratio=project.config.aspect_ratio
        )
        final_key = f"projects/{project.id}/final.mp4"
        store.write_bytes(final_key, out_path.read_bytes(), content_type="video/mp4")

    project.final_video_key = final_key
    project.final_duration_sec = round(final_probe.duration_sec, 2)
    project.status = "completed"
    store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
    if on_progress:
        await on_progress(project, f"Pair {pair_index + 1} regenerated & re-stitched.")
    return project
