"""Top-level Google ADK entrypoint & pluggable workflow runner for Step Through Photos."""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path

from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import ProjectState, estimate_pipeline_duration_sec
from step_through_agent.tools.storage import StorageBackend, create_storage
from step_through_agent.tools.video_gen import generate_pair_clip_omni
from step_through_agent.tools.video_stitcher import probe_video, stitch_clips
from step_through_agent.workflows.base import (
    ProgressCallback,
    clear_runtime_hook,
    set_runtime_hook,
)
from step_through_agent.workflows.registry import (
    DEFAULT_WORKFLOW_ID,
    get_workflow,
    list_workflows,
    register_workflow,
)

logger = logging.getLogger(__name__)

# Default root ADK agent (name kept in sync with agents-cli-manifest.yaml)
root_agent = get_workflow(DEFAULT_WORKFLOW_ID).build_agent()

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
    """Execute the ADK SequentialAgent pipeline selected by `project.config.workflow_id`."""
    cfg = settings or get_settings()
    store = storage or create_storage(cfg)
    if project.started_at is None:
        project.started_at = time.time()
    if project.estimated_total_sec is None:
        project.estimated_total_sec = estimate_pipeline_duration_sec(
            len(project.photos), project.config, max_parallel_clips=cfg.max_parallel_clips
        )
    project.completed_at = None
    project.elapsed_sec = None
    store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
    workflow = get_workflow(project.config.workflow_id)
    workflow_app = App(root_agent=workflow.build_agent(), name="step_through_agent")

    session_service = InMemorySessionService()
    runner = Runner(app=workflow_app, session_service=session_service)

    session = await session_service.create_session(
        app_name=workflow_app.name,
        user_id="studio-user",
        state={
            "project_id": project.id,
            "project_state": project.model_dump(mode="json"),
        },
    )
    set_runtime_hook(session.id, store, on_progress, cfg)
    try:
        user_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"Generate step-through video for project {project.id} "
                        f"using workflow '{workflow.metadata.id}'."
                    )
                )
            ],
        )
        async for _event in runner.run_async(
            user_id="studio-user",
            session_id=session.id,
            new_message=user_msg,
        ):
            pass
        return ProjectState.model_validate(store.read_json(f"projects/{project.id}/state.json"))
    except Exception as exc:
        logger.exception("ADK pipeline failed for project %s", project.id)
        project = ProjectState.model_validate(store.read_json(f"projects/{project.id}/state.json"))
        project.status = "failed"
        project.completed_at = time.time()
        if project.started_at is not None:
            project.elapsed_sec = round(max(0.0, project.completed_at - project.started_at), 1)
        project.error = str(exc)
        store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
        if on_progress:
            await on_progress(project, f"Pipeline failed: {exc}")
        raise
    finally:
        clear_runtime_hook(session.id)


async def regenerate_single_pair(
    project: ProjectState,
    pair_index: int,
    *,
    extra_direction: str = "",
    storage: StorageBackend | None = None,
    on_progress: ProgressCallback | None = None,
    settings: Settings | None = None,
) -> ProjectState:
    """Re-generate one specific scene clip on Omni 1.2 and re-stitch the final video."""
    cfg = settings or get_settings()
    store = storage or create_storage(cfg)
    if pair_index < 0 or pair_index >= len(project.pairs):
        raise ValueError(f"Invalid scene/pair index: {pair_index}")
    if not project.storyboard:
        raise ValueError("Project has no storyboard yet; run full generation first.")

    pair = project.pairs[pair_index]
    plan = next(p for p in project.storyboard.pair_plans if p.pair_index == pair_index)
    photo_by_id = {p.id: p for p in project.photos}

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
    origin_bytes = store.read_bytes(origin_key)
    target_bytes = store.read_bytes(target_key)

    pair.status = "generating"
    project.status = "generating_clips"
    store.write_json(f"projects/{project.id}/state.json", project.model_dump(mode="json"))
    label = pair.title or f"Scene {pair_index + 1}"
    if on_progress:
        await on_progress(project, f"Regenerating {label} with {cfg.omni_video_model}...")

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
        await on_progress(project, f"{label} regenerated & re-stitched.")
    return project


__all__ = [
    "app",
    "get_workflow",
    "list_workflows",
    "regenerate_single_pair",
    "register_workflow",
    "root_agent",
    "run_pipeline_for_project",
]
