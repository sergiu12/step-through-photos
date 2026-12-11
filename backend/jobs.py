"""Async project state & SSE event broadcaster for Step Through Photos."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections import defaultdict

from step_through_agent.agent import regenerate_single_pair, run_pipeline_for_project
from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import (
    GenerationConfig,
    PhotoItem,
    ProjectState,
    SubjectPin,
    estimate_pipeline_duration_sec,
)
from step_through_agent.tools.image_prep import normalize_uploaded_photo
from step_through_agent.tools.storage import StorageBackend, create_storage

logger = logging.getLogger(__name__)


class JobManager:
    """Manages projects, background ADK tasks, and SSE subscriber queues."""

    def __init__(
        self,
        storage: StorageBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage = storage or create_storage(self.settings)
        self._subscribers: dict[str, set[asyncio.Queue[str]]] = defaultdict(set)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def _state_key(self, project_id: str) -> str:
        return f"projects/{project_id}/state.json"

    def create_project(
        self, config: GenerationConfig | None = None, owner_email: str = "local-dev"
    ) -> ProjectState:
        project_id = uuid.uuid4().hex[:12]
        project = ProjectState(
            id=project_id,
            owner_email=owner_email,
            updated_at=time.time(),
            config=config or GenerationConfig(),
        )
        self.save_project(project)
        return project

    def list_projects(self, owner_email: str | None = None, limit: int = 20) -> list[ProjectState]:
        """List saved projects (optionally filtered by owner_email), newest first."""
        keys = [k for k in self.storage.list_keys("projects/") if k.endswith("/state.json")]
        projects: list[ProjectState] = []
        for key in keys:
            try:
                proj = ProjectState.model_validate(self.storage.read_json(key))
                if owner_email and proj.owner_email != owner_email:
                    continue
                projects.append(proj)
            except Exception as exc:
                logger.warning("Skipping unreadable project state %s: %s", key, exc)
        projects.sort(key=lambda p: p.updated_at or p.started_at or 0.0, reverse=True)
        return projects[:limit]

    def is_actively_running(self, project_id: str) -> bool:
        task = self._tasks.get(project_id)
        return bool(task and not task.done())

    def get_project(self, project_id: str) -> ProjectState:
        key = self._state_key(project_id)
        if not self.storage.exists(key):
            raise KeyError(f"Project not found: {project_id}")
        proj = ProjectState.model_validate(self.storage.read_json(key))
        active_statuses = {
            "analyzing",
            "directing",
            "preparing_frames",
            "generating_clips",
            "qa_checking",
            "stitching",
        }
        proj.stalled = proj.status in active_statuses and not self.is_actively_running(project_id)
        return proj

    def save_project(self, project: ProjectState) -> None:
        project.updated_at = time.time()
        self.storage.write_json(self._state_key(project.id), project.model_dump(mode="json"))

    def add_photo(self, project_id: str, filename: str, raw_bytes: bytes) -> PhotoItem:
        project = self.get_project(project_id)
        normalized_bytes, width, height = normalize_uploaded_photo(raw_bytes)
        photo_id = uuid.uuid4().hex[:10]
        storage_key = f"projects/{project_id}/photos/{photo_id}.jpg"
        self.storage.write_bytes(storage_key, normalized_bytes, content_type="image/jpeg")

        item = PhotoItem(
            id=photo_id,
            filename=filename,
            storage_key=storage_key,
            width=width,
            height=height,
            order_index=len(project.photos),
        )
        project.photos.append(item)
        self.save_project(project)
        return item

    def rename_project(self, project_id: str, name: str) -> ProjectState:
        with self._locks[project_id]:
            project = self.get_project(project_id)
            project.name = name.strip()[:100]
            self.save_project(project)
            return project

    def delete_photo(self, project_id: str, photo_id: str) -> ProjectState:
        project = self.get_project(project_id)
        project.photos = [p for p in project.photos if p.id != photo_id]
        for idx, photo in enumerate(project.photos):
            photo.order_index = idx
        self.save_project(project)
        return project

    def update_photos(
        self,
        project_id: str,
        *,
        order: list[str] | None = None,
        pins: dict[str, SubjectPin | None] | None = None,
        config: GenerationConfig | None = None,
    ) -> ProjectState:
        with self._locks[project_id]:
            project = self.get_project(project_id)
            by_id = {p.id: p for p in project.photos}

            if order is not None:
                reordered: list[PhotoItem] = []
                for pid in order:
                    if pid in by_id:
                        reordered.append(by_id[pid])
                # Append any photos not listed in `order` defensively
                seen = {p.id for p in reordered}
                for p in project.photos:
                    if p.id not in seen:
                        reordered.append(p)
                for idx, p in enumerate(reordered):
                    p.order_index = idx
                project.photos = reordered

            if pins is not None:
                for pid, pin in pins.items():
                    if pid in by_id:
                        by_id[pid].pin = pin

            if config is not None:
                project.config = config

            self.save_project(project)
            return project

    def subscribe(self, project_id: str) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue()
        self._subscribers[project_id].add(q)
        return q

    def unsubscribe(self, project_id: str, q: asyncio.Queue[str]) -> None:
        self._subscribers[project_id].discard(q)

    async def broadcast(self, project: ProjectState, message: str = "") -> None:
        payload = json.dumps(
            {
                "type": "state",
                "message": message,
                "project": project.model_dump(mode="json"),
            }
        )
        for q in list(self._subscribers.get(project.id, ())):
            await q.put(payload)

    def start_generation(self, project_id: str) -> ProjectState:
        project = self.get_project(project_id)
        if len(project.photos) < 2:
            raise ValueError("Upload at least 2 photos to generate a video.")
        unpinned = [p.order_index + 1 for p in project.photos if p.pin is None]
        if unpinned:
            raise ValueError(
                f"Please click on the person in every photo before generating (missing: {unpinned})."
            )
        existing = self._tasks.get(project_id)
        if existing and not existing.done():
            return project

        project.status = "analyzing"
        project.error = None
        project.stalled = False
        if project.started_at is None:
            project.started_at = time.time()
        project.completed_at = None
        project.elapsed_sec = None
        project.estimated_total_sec = estimate_pipeline_duration_sec(
            len(project.photos),
            project.config,
            max_parallel_clips=self.settings.max_parallel_clips,
        )
        resuming = any(p.status == "ready" for p in project.pairs)
        if resuming:
            project.activity_log.append("Resuming pipeline from saved progress...")
        else:
            project.activity_log = ["Starting Step Through Photos ADK pipeline..."]
        self.save_project(project)

        async def _runner() -> None:
            try:
                await run_pipeline_for_project(
                    project,
                    storage=self.storage,
                    on_progress=self.broadcast,
                    settings=self.settings,
                )
            except Exception as exc:
                logger.exception("Generation task failed for %s: %s", project_id, exc)

        self._tasks[project_id] = asyncio.create_task(_runner())
        return project

    def start_pair_regeneration(
        self, project_id: str, pair_index: int, extra_direction: str = ""
    ) -> ProjectState:
        project = self.get_project(project_id)
        existing = self._tasks.get(project_id)
        if existing and not existing.done():
            raise ValueError("A generation task is already running for this project.")

        async def _runner() -> None:
            try:
                await regenerate_single_pair(
                    project,
                    pair_index,
                    extra_direction=extra_direction,
                    storage=self.storage,
                    on_progress=self.broadcast,
                    settings=self.settings,
                )
            except Exception as exc:
                logger.exception("Pair regeneration failed for %s[%d]: %s", project_id, pair_index, exc)

        self._tasks[project_id] = asyncio.create_task(_runner())
        return project
