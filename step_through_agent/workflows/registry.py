"""Central registry of pluggable ADK generation workflows."""

from __future__ import annotations

from step_through_agent.schemas import WorkflowMetadata
from step_through_agent.workflows.base import WorkflowSpec
from step_through_agent.workflows.direct_pair import (
    DIRECT_PAIR_WORKFLOW,
)
from step_through_agent.workflows.direct_pair import (
    WORKFLOW_ID as DEFAULT_WORKFLOW_ID,
)
from step_through_agent.workflows.frozen_world import FROZEN_WORLD_WORKFLOW

_REGISTRY: dict[str, WorkflowSpec] = {}


def register_workflow(spec: WorkflowSpec) -> None:
    """Register (or override) a WorkflowSpec so it becomes available in the API & UI."""
    _REGISTRY[spec.metadata.id] = spec


def get_workflow(workflow_id: str | None = None) -> WorkflowSpec:
    """Look up a registered workflow by ID (defaults to `direct_pair_transition`)."""
    wid = workflow_id or DEFAULT_WORKFLOW_ID
    if wid not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown workflow_id '{wid}'. Available workflows: {available}")
    return _REGISTRY[wid]


def list_workflows() -> list[WorkflowMetadata]:
    """Return metadata for all registered workflows in display order."""
    return [spec.metadata for spec in _REGISTRY.values()]


# Register built-in workflows
register_workflow(DIRECT_PAIR_WORKFLOW)
register_workflow(FROZEN_WORLD_WORKFLOW)
