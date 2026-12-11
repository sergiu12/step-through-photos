"""Central registry of pluggable ADK generation workflows."""

from __future__ import annotations

from step_through_agent.schemas import WorkflowMetadata
from step_through_agent.workflows.base import WorkflowSpec
from step_through_agent.workflows.direct_pair import DIRECT_PAIR_WORKFLOW
from step_through_agent.workflows.frozen_world import FROZEN_WORLD_WORKFLOW
from step_through_agent.workflows.frozen_world import (
    WORKFLOW_ID as DEFAULT_WORKFLOW_ID,
)

_REGISTRY: dict[str, WorkflowSpec] = {}


def register_workflow(spec: WorkflowSpec) -> None:
    """Register (or override) a WorkflowSpec so it becomes available in the API & UI."""
    _REGISTRY[spec.metadata.id] = spec


def get_workflow(workflow_id: str | None = None) -> WorkflowSpec:
    """Look up a registered workflow by ID (defaults to `frozen_world_walkthrough`)."""
    wid = workflow_id or DEFAULT_WORKFLOW_ID
    if wid not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown workflow_id '{wid}'. Available workflows: {available}")
    return _REGISTRY[wid]


def list_workflows(*, include_hidden: bool = False) -> list[WorkflowMetadata]:
    """Return metadata for registered workflows in display order.

    Legacy workflows (such as `direct_pair_transition`) have `visible_in_ui=False` and remain
    callable via `get_workflow(...)` for backward compatibility while omitted from the UI list.
    """
    return [
        spec.metadata
        for spec in _REGISTRY.values()
        if include_hidden or spec.metadata.visible_in_ui
    ]


# Register built-in workflows (Continuous Walkthrough primary; Direct Pair kept for backward compatibility)
register_workflow(FROZEN_WORLD_WORKFLOW)
register_workflow(DIRECT_PAIR_WORKFLOW)
