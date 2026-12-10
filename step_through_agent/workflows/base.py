"""Base workflow abstractions and shared ADK runtime helpers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from google.adk.agents import SequentialAgent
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
