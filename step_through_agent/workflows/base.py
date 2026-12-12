"""Base workflow abstractions and shared ADK runtime helpers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import ProjectState, WorkflowMetadata
from step_through_agent.tools.storage import StorageBackend, create_storage

ProgressCallback = Callable[[ProjectState, str], Awaitable[None]]

# Runtime hook table keyed by ADK session_id so stages share storage, settings, and SSE callbacks
_RUNTIME_HOOKS: dict[str, tuple[StorageBackend, ProgressCallback | None, Settings]] = {}


def set_runtime_hook(
    session_id: str,
    storage: StorageBackend,
    callback: ProgressCallback | None,
    settings: Settings,
) -> None:
    _RUNTIME_HOOKS[session_id] = (storage, callback, settings)


def clear_runtime_hook(session_id: str) -> None:
    _RUNTIME_HOOKS.pop(session_id, None)


def get_runtime(ctx: InvocationContext) -> tuple[StorageBackend, ProgressCallback | None, Settings]:
    hook = _RUNTIME_HOOKS.get(ctx.session.id)
    if hook:
        return hook
    settings = get_settings()
    return create_storage(settings), None, settings


def text_event(author: str, message: str) -> Event:
    return Event(
        author=author,
        content=types.Content(role="model", parts=[types.Part(text=message)]),
    )


def load_project(ctx: InvocationContext, storage: StorageBackend) -> ProjectState:
    project_id = ctx.session.state.get("project_id")
    if project_id and storage.exists(f"projects/{project_id}/state.json"):
        return ProjectState.model_validate(storage.read_json(f"projects/{project_id}/state.json"))
    raw = ctx.session.state.get("project_state")
    if isinstance(raw, dict):
        return ProjectState.model_validate(raw)
    raise ValueError("No project_state or project_id found in ADK session state.")


async def save_and_notify(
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


@dataclass(frozen=True)
class WorkflowSpec:
    """Declarative specification for a pluggable Step Through Photos ADK workflow.

    Contributors can add new video-generation workflows by creating a `WorkflowSpec`
    with custom ADK `BaseAgent` stages and registering it via `register_workflow(...)`.
    """

    metadata: WorkflowMetadata
    build_agent: Callable[[], SequentialAgent]


def create_workflow_from_template(
    *,
    metadata: WorkflowMetadata,
    director_stage_factory: Callable[[], BaseAgent],
    keyframe_stage_factory: Callable[[], BaseAgent],
    planner_stage_factory: Callable[[], BaseAgent] | None = None,
    agent_name: str | None = None,
    pre_stages_factory: Callable[[], list[BaseAgent]] | None = None,
    post_stages_factory: Callable[[], list[BaseAgent]] | None = None,
) -> WorkflowSpec:
    """Compose a generalized ADK workflow by plugging custom stages into the standard pipeline.

    Default template order:
      [pre_stages...] -> SubjectAnalyzerStage -> [planner_stage] -> director_stage
      -> keyframe_stage -> ParallelSceneClipGeneratorStage -> VideoStitcherStage
      -> HolisticDirectorCriticStage -> [post_stages...]
    """
    from step_through_agent.workflows.common_stages import (
        HolisticDirectorCriticStage,
        ParallelSceneClipGeneratorStage,
        SubjectAnalyzerStage,
        VideoStitcherStage,
    )

    def _build() -> SequentialAgent:
        stages: list[BaseAgent] = []
        if pre_stages_factory:
            stages.extend(pre_stages_factory())
        stages.append(SubjectAnalyzerStage(name="subject_analyzer"))
        if planner_stage_factory:
            stages.append(planner_stage_factory())
        stages.extend(
            [
                director_stage_factory(),
                keyframe_stage_factory(),
                ParallelSceneClipGeneratorStage(name="parallel_scene_generator"),
                VideoStitcherStage(name="video_stitcher"),
                HolisticDirectorCriticStage(name="holistic_director_critic"),
            ]
        )
        if post_stages_factory:
            stages.extend(post_stages_factory())
        return SequentialAgent(
            name=agent_name or f"{metadata.id}_pipeline",
            description=metadata.description,
            sub_agents=stages,
        )

    return WorkflowSpec(metadata=metadata, build_agent=_build)
