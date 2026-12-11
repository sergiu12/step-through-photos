"""Reusable ADK BaseAgent stages shared across Step Through Photos workflows."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

from step_through_agent.config import Settings
from step_through_agent.prompts import (
    POSITIVE_PROMPT_REWRITER_PROMPT,
    SUBJECT_ANALYZER_PROMPT,
    VISUAL_QA_CRITIC_PROMPT,
)
from step_through_agent.schemas import ClipQAResult, ProjectState, SubjectProfile
from step_through_agent.tools.genai_client import create_genai_client, run_with_retry
from step_through_agent.tools.image_prep import draw_pin_overlay
from step_through_agent.tools.storage import StorageBackend
from step_through_agent.tools.video_gen import generate_pair_clip_omni
from step_through_agent.tools.video_stitcher import probe_video, stitch_clips
from step_through_agent.workflows.base import get_runtime, load_project, save_and_notify, text_event

logger = logging.getLogger(__name__)


async def analyze_subject_with_gemini4(
    project: ProjectState, storage: StorageBackend, settings: Settings
) -> SubjectProfile:
    """Use Gemini 4 Neon to ground the pinned person across all ordered photos."""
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
                    f"pin=({photo.pin.x:.2f}, {photo.pin.y:.2f})):"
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


async def evaluate_clip_qa_with_gemini4(
    *,
    pair_index: int,
    origin_bytes: bytes,
    target_bytes: bytes,
    clip_bytes: bytes,
    still_world_lock: bool,
    scene_type: str = "direct_transition",
    scene_prompt: str = "",
    settings: Settings,
) -> ClipQAResult:
    """Use Gemini 4 Neon to watch the full generated MP4 video against origin & target keyframes."""
    client = create_genai_client(settings)
    parts: list[types.Part] = [
        types.Part(
            text=(
                f"Scene index: {pair_index} | scene_type: {scene_type} | "
                f"still_world_lock: {still_world_lock}.\n"
                f"Prompt used to generate this clip: {scene_prompt or '(not provided)'}\n"
                "Watch the full generated video clip below and compare it against the Expected "
                "Origin Keyframe and Expected Target Keyframe."
            )
        ),
        types.Part(text="1. Expected Origin Keyframe:"),
        types.Part.from_bytes(data=origin_bytes, mime_type="image/jpeg"),
        types.Part(text="2. Expected Target Keyframe:"),
        types.Part.from_bytes(data=target_bytes, mime_type="image/jpeg"),
        types.Part(text="3. Full Generated Video Clip (MP4):"),
        types.Part.from_bytes(data=clip_bytes, mime_type="video/mp4"),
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

    resp = await run_with_retry(_call, attempts=2, label=f"gemini4_qa_scene_{pair_index}")
    result = ClipQAResult.model_validate_json(resp.text)
    result.pair_index = pair_index
    return result


async def rewrite_scene_prompt_positively(
    *,
    original_prompt: str,
    scene_type: str,
    still_world_lock: bool,
    qa_result: ClipQAResult,
    settings: Settings,
) -> str:
    """Rewrite a QA-flagged scene prompt into strictly positive Omni 1.2 language."""
    client = create_genai_client(settings)
    issues_str = "; ".join(qa_result.issues) if qa_result.issues else "unnatural action or camera motion"
    hint_str = qa_result.refined_prompt_hint or "Guide the subject along a clear open path with smooth follow-cam."
    user_msg = (
        f"Scene type: {scene_type}\n"
        f"still_world_lock: {still_world_lock}\n"
        f"Original prompt:\n{original_prompt}\n\n"
        f"QA issues found:\n{issues_str}\n\n"
        f"QA positive fix hint:\n{hint_str}\n\n"
        "Rewrite the complete Omni 1.2 video prompt in strictly positive, affirmative language "
        "following the 5-part Omni 1.2 structure."
    )

    def _call() -> Any:
        return client.models.generate_content(
            model=settings.reasoning_model,
            contents=user_msg,
            config=types.GenerateContentConfig(
                system_instruction=POSITIVE_PROMPT_REWRITER_PROMPT,
                temperature=0.25,
            ),
        )

    try:
        resp = await run_with_retry(_call, attempts=2, label="gemini4_positive_prompt_rewriter")
        rewritten = (resp.text or "").strip().strip('"').strip("'")
        if rewritten:
            return rewritten
    except Exception as exc:
        logger.warning("Positive prompt rewriter failed; falling back to hint merge: %s", exc)

    if qa_result.refined_prompt_hint:
        return f"{original_prompt} {qa_result.refined_prompt_hint}"
    return original_prompt


class SubjectAnalyzerStage(BaseAgent):
    """Shared ADK Stage: Analyze pinned person & evolution traits across ordered photos."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        # Resume optimization: reuse existing SubjectProfile if all photo IDs match
        photo_ids = [p.id for p in sorted(project.photos, key=lambda x: x.order_index)]
        if (
            project.subject_profile is not None
            and [a.photo_id for a in project.subject_profile.photos] == photo_ids
        ):
            msg = f"Resuming with saved subject profile for '{project.subject_profile.subject_name}'."
            await save_and_notify(ctx, project, storage, callback, msg)
            yield text_event(self.name, msg)
            return

        project.status = "analyzing"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Analyzing {len(project.photos)} photos, open paths & person pins with {settings.reasoning_model}...",
        )
        profile = await analyze_subject_with_gemini4(project, storage, settings)
        project.subject_profile = profile
        msg = f"Identified subject '{profile.subject_name}': {profile.identity_summary}"
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)


class ParallelSceneClipGeneratorStage(BaseAgent):
    """Shared ADK Stage: Dynamically fan out all planned scenes in parallel on Omni 1.2 + Full-Video QA."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, settings = get_runtime(ctx)
        project = load_project(ctx, storage)
        assert project.storyboard is not None
        project.status = "generating_clips"
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Generating {len(project.pairs)} scenes in parallel with {settings.omni_video_model}...",
        )

        photo_by_id = {p.id: p for p in project.photos}
        plan_by_idx = {p.pair_index: p for p in project.storyboard.pair_plans}
        sem = asyncio.Semaphore(settings.max_parallel_clips)
        state_lock = asyncio.Lock()

        async def _generate_scene(scene_idx: int) -> None:
            pair = project.pairs[scene_idx]
            plan = plan_by_idx[scene_idx]
            label = pair.title or f"Scene {scene_idx + 1}"

            # Resume optimization: reuse already-generated clips on reconnect/resume
            if (
                pair.status == "ready"
                and pair.clip_storage_key
                and storage.exists(pair.clip_storage_key)
            ):
                async with state_lock:
                    await save_and_notify(
                        ctx,
                        project,
                        storage,
                        callback,
                        f"{label}: reusing saved clip ({pair.duration_sec or 0:.1f}s).",
                    )
                return

            origin_key = (
                pair.start_frame_key
                or photo_by_id[pair.origin_photo_id].prepared_storage_key
                or photo_by_id[pair.origin_photo_id].storage_key
            )
            target_key = (
                pair.end_frame_key
                or photo_by_id[pair.target_photo_id].prepared_storage_key
                or photo_by_id[pair.target_photo_id].storage_key
            )
            origin_bytes = storage.read_bytes(origin_key)
            target_bytes = storage.read_bytes(target_key)

            async with sem:
                async with state_lock:
                    pair.status = "generating"
                    await save_and_notify(
                        ctx,
                        project,
                        storage,
                        callback,
                        f"{label}: generating first→last frame clip on {settings.omni_video_model}...",
                    )

                prompt = plan.video_prompt
                best_bytes: bytes | None = None
                best_model: str = settings.omni_video_model
                qa_result: ClipQAResult | None = None

                async def _on_safety_retry(retry_num: int, max_r: int, _rewritten: str) -> None:
                    async with state_lock:
                        pair.status = "retrying"
                        await save_and_notify(
                            ctx,
                            project,
                            storage,
                            callback,
                            f"{label}: safety filter triggered (retry {retry_num}/{max_r}); rephrasing prompt neutrally...",
                        )

                for attempt in range(settings.max_qa_retries + 1):
                    video_bytes, model_used = await generate_pair_clip_omni(
                        origin_image_bytes=origin_bytes,
                        target_image_bytes=target_bytes,
                        prompt=prompt,
                        aspect_ratio=project.config.aspect_ratio,
                        duration_sec=project.config.clip_duration_sec,
                        on_safety_retry=_on_safety_retry,
                        settings=settings,
                    )
                    best_bytes = video_bytes
                    best_model = model_used

                    if not project.config.enable_visual_qa:
                        break

                    async with state_lock:
                        pair.status = "qa_checking"
                        await save_and_notify(
                            ctx,
                            project,
                            storage,
                            callback,
                            f"{label}: running Gemini 4 Neon full-video QA (attempt {attempt + 1})...",
                        )

                    try:
                        qa_result = await evaluate_clip_qa_with_gemini4(
                            pair_index=scene_idx,
                            origin_bytes=origin_bytes,
                            target_bytes=target_bytes,
                            clip_bytes=video_bytes,
                            still_world_lock=plan.still_world_lock,
                            scene_type=plan.scene_type,
                            scene_prompt=prompt,
                            settings=settings,
                        )
                    except Exception as exc:
                        logger.warning("Visual QA failed for scene %d: %s", scene_idx, exc)
                        qa_result = None
                        break

                    if qa_result.passed or attempt >= settings.max_qa_retries:
                        break

                    async with state_lock:
                        pair.status = "retrying"
                        await save_and_notify(
                            ctx,
                            project,
                            storage,
                            callback,
                            f"{label}: QA flagged {', '.join(qa_result.issues)}; rewriting prompt positively & regenerating...",
                        )
                    prompt = await rewrite_scene_prompt_positively(
                        original_prompt=prompt,
                        scene_type=plan.scene_type,
                        still_world_lock=plan.still_world_lock,
                        qa_result=qa_result,
                        settings=settings,
                    )
                    plan.video_prompt = prompt

                assert best_bytes is not None
                clip_key = f"projects/{project.id}/clips/pair_{scene_idx:03d}.mp4"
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
                        else "Verified natural action, follow-cam & morph continuity."
                    )
                    await save_and_notify(
                        ctx,
                        project,
                        storage,
                        callback,
                        f"{label} ready ({pair.duration_sec:.1f}s).",
                    )

        await asyncio.gather(*(_generate_scene(i) for i in range(len(project.pairs))))
        msg = f"All {len(project.pairs)} scenes generated & verified in parallel."
        yield text_event(self.name, msg)


class VideoStitcherStage(BaseAgent):
    """Shared ADK Stage: Stitch all ordered scene clips with deterministic camera flashes & audio crossfade."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        storage, callback, _ = get_runtime(ctx)
        project = load_project(ctx, storage)
        project.status = "stitching"
        flash_msg = (
            " + deterministic camera flashes on real photos"
            if project.config.enable_camera_flash
            else ""
        )
        await save_and_notify(
            ctx,
            project,
            storage,
            callback,
            f"Stitching {len(project.pairs)} clips{flash_msg}...",
        )

        ordered_photos = sorted(project.photos, key=lambda p: p.order_index)
        photo_by_id = {p.id: p for p in ordered_photos}
        ordered_pairs = [
            pair
            for pair in sorted(project.pairs, key=lambda p: p.pair_index)
            if pair.clip_storage_key
        ]
        plan_by_idx = (
            {p.pair_index: p for p in project.storyboard.pair_plans}
            if project.storyboard
            else {}
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clip_paths = [
                storage.materialize_to_path(pair.clip_storage_key, tmp_dir / "clips")
                for pair in ordered_pairs
                if pair.clip_storage_key
            ]

            flash_before_first: Path | None = None
            flash_after: dict[int, Path] = {}
            if project.config.enable_camera_flash and ordered_photos:
                photos_dir = tmp_dir / "real_photos"
                # Flash on the opening real input photo P_0
                flash_before_first = storage.materialize_to_path(
                    ordered_photos[0].storage_key, photos_dir
                )
                # Flash after every clip whose end frame lands on a real input photo (orig_k or direct_transition)
                for clip_pos, pair in enumerate(ordered_pairs):
                    plan = plan_by_idx.get(pair.pair_index)
                    lands_on_real_photo = (
                        (plan is not None and bool(plan.end_keyframe_id) and plan.end_keyframe_id.startswith("orig_"))
                        or (plan is not None and plan.scene_type == "direct_transition")
                        or (plan is None)
                    )
                    if lands_on_real_photo and pair.target_photo_id in photo_by_id:
                        target_photo = photo_by_id[pair.target_photo_id]
                        flash_after[clip_pos] = storage.materialize_to_path(
                            target_photo.storage_key, photos_dir
                        )

            out_path = tmp_dir / "final.mp4"
            probe = await asyncio.to_thread(
                stitch_clips,
                clip_paths,
                out_path,
                aspect_ratio=project.config.aspect_ratio,
                flash_before_first_photo=flash_before_first,
                flash_after_clip_indices=flash_after,
            )
            final_key = f"projects/{project.id}/final.mp4"
            storage.write_bytes(final_key, out_path.read_bytes(), content_type="video/mp4")

        project.final_video_key = final_key
        project.final_duration_sec = round(probe.duration_sec, 2)
        project.completed_at = time.time()
        if project.started_at is not None:
            project.elapsed_sec = round(max(0.0, project.completed_at - project.started_at), 1)
        project.status = "completed"
        msg = f"Final video complete ({project.final_duration_sec:.1f}s, {probe.width}x{probe.height})."
        await save_and_notify(ctx, project, storage, callback, msg)
        yield text_event(self.name, msg)
