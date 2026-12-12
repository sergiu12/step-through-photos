"""Unified FastAPI + Google ADK server serving the API, SSE stream, and React Studio SPA."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
from collections.abc import AsyncGenerator
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.adk.cli.fast_api import get_fast_api_app
from pydantic import BaseModel

from backend.jobs import JobManager
from step_through_agent.config import Settings, get_settings
from step_through_agent.schemas import GenerationConfig, SubjectPin
from step_through_agent.tools.storage import StorageBackend
from step_through_agent.tools.video_stitcher import check_ffmpeg_available
from step_through_agent.workflows.registry import list_workflows

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
try:
    APP_VERSION = pkg_version("step-through-photos")
except PackageNotFoundError:
    APP_VERSION = "0.6.0"


class UpdateProjectRequest(BaseModel):
    order: list[str] | None = None
    pins: dict[str, SubjectPin | None] | None = None
    config: GenerationConfig | None = None


class RenameProjectRequest(BaseModel):
    name: str


class RegeneratePairRequest(BaseModel):
    extra_direction: str = ""


def _resolve_user_from_request(request: Request) -> dict[str, object]:
    """Extract authenticated user identity from Cloud Run IAP headers (or local dev fallback)."""
    raw_email = request.headers.get("x-goog-authenticated-user-email", "").strip()
    if raw_email:
        # IAP prefixes emails with 'accounts.google.com:'
        email = raw_email.split(":", 1)[-1].strip()
        return {
            "authenticated": True,
            "email": email,
            "auth_mode": "iap",
            "logout_url": "/_gcp_iap/clear_login_cookie",
        }
    return {
        "authenticated": False,
        "email": "local-dev",
        "auth_mode": "local",
        "logout_url": None,
    }


def create_app(
    *,
    storage: StorageBackend | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the FastAPI application embedding both ADK routes and Studio endpoints."""
    cfg = settings or get_settings()
    manager = JobManager(storage=storage, settings=cfg)

    allow_origins = (
        os.getenv("ALLOW_ORIGINS", "").split(",")
        if os.getenv("ALLOW_ORIGINS")
        else ["*"]
    )

    api: FastAPI = get_fast_api_app(
        agents_dir=str(ROOT_DIR),
        web=False,
        allow_origins=allow_origins,
    )
    api.title = "Step Through Photos"
    api.description = "ADK + Gemini 4 + Nano Banana 2.1/Pro + Omni 1.2 Photo-to-Video Studio"
    api.state.job_manager = manager

    @api.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": APP_VERSION,
            "ffmpeg": check_ffmpeg_available(),
            "storage": "gcs" if cfg.gcs_bucket else "local",
            "workflows": [w.id for w in list_workflows()],
            "models": {
                "director": cfg.director_model,
                "reasoning": cfg.reasoning_model,
                "nano_banana_default": cfg.nano_banana_default_model,
                "nano_banana_pro": cfg.nano_banana_pro_model,
                "nano_banana_3": cfg.nano_banana_3_model,
                "omni_video": cfg.omni_video_model,
            },
        }

    @api.get("/api/me")
    async def get_current_user(request: Request) -> dict[str, object]:
        return _resolve_user_from_request(request)

    @api.get("/api/workflows")
    async def get_workflows() -> list[dict[str, object]]:
        return [w.model_dump(mode="json") for w in list_workflows()]

    @api.get("/api/projects")
    async def list_projects(request: Request) -> list[dict[str, object]]:
        user = _resolve_user_from_request(request)
        owner = str(user["email"])
        projects = manager.list_projects(owner_email=owner, limit=25)
        summaries = []
        for p in projects:
            ready_clips = sum(1 for pair in p.pairs if pair.status == "ready")
            summaries.append(
                {
                    "id": p.id,
                    "name": p.name,
                    "status": p.status,
                    "updated_at": p.updated_at,
                    "subject_name": p.config.subject_name,
                    "workflow_id": p.config.workflow_id,
                    "photo_count": len(p.photos),
                    "pinned_count": sum(1 for ph in p.photos if ph.pin is not None),
                    "total_scenes": len(p.pairs),
                    "ready_scenes": ready_clips,
                    "has_final_video": bool(p.final_video_key),
                    "thumbnail_key": p.photos[0].storage_key if p.photos else None,
                }
            )
        return summaries

    @api.post("/api/projects")
    async def create_project(
        request: Request, config: GenerationConfig | None = None
    ) -> dict[str, object]:
        user = _resolve_user_from_request(request)
        project = manager.create_project(config, owner_email=str(user["email"]))
        return project.model_dump(mode="json")

    @api.get("/api/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, object]:
        try:
            return manager.get_project(project_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.patch("/api/projects/{project_id}")
    async def rename_project(project_id: str, body: RenameProjectRequest) -> dict[str, object]:
        try:
            return manager.rename_project(project_id, body.name).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/api/projects/{project_id}/photos")
    async def upload_photos(
        project_id: str, files: Annotated[list[UploadFile], File(...)]
    ) -> dict[str, object]:
        try:
            manager.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        added = []
        for f in files:
            raw = await f.read()
            if not raw:
                continue
            try:
                item = manager.add_photo(project_id, f.filename or "photo.jpg", raw)
                added.append(item.model_dump(mode="json"))
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid image '{f.filename}': {exc}"
                ) from exc

        project = manager.get_project(project_id)
        return {"added": added, "project": project.model_dump(mode="json")}

    @api.delete("/api/projects/{project_id}/photos/{photo_id}")
    async def delete_photo(project_id: str, photo_id: str) -> dict[str, object]:
        try:
            project = manager.delete_photo(project_id, photo_id)
            return project.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.patch("/api/projects/{project_id}/photos")
    async def update_photos(project_id: str, body: UpdateProjectRequest) -> dict[str, object]:
        try:
            project = manager.update_photos(
                project_id,
                order=body.order,
                pins=body.pins,
                config=body.config,
            )
            return project.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post("/api/projects/{project_id}/generate")
    async def generate_video(project_id: str) -> dict[str, object]:
        try:
            project = manager.start_generation(project_id)
            return project.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/projects/{project_id}/pairs/{pair_index}/regenerate")
    async def regenerate_pair(
        project_id: str, pair_index: int, body: RegeneratePairRequest | None = None
    ) -> dict[str, object]:
        try:
            project = manager.start_pair_regeneration(
                project_id,
                pair_index,
                extra_direction=(body.extra_direction if body else ""),
            )
            return project.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/projects/{project_id}/events")
    async def project_events(project_id: str, request: Request) -> StreamingResponse:
        try:
            initial = manager.get_project(project_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        queue = manager.subscribe(project_id)

        async def event_stream() -> AsyncGenerator[str, None]:
            try:
                init_payload = json.dumps(
                    {"type": "state", "message": "", "project": initial.model_dump(mode="json")}
                )
                yield f"data: {init_payload}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        data = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {data}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                manager.unsubscribe(project_id, queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @api.get("/api/projects/{project_id}/media/{media_path:path}")
    async def serve_media(project_id: str, media_path: str, request: Request) -> Response:
        key = f"projects/{project_id}/{media_path.lstrip('/')}"
        try:
            data = manager.storage.read_bytes(key)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Media not found") from exc

        content_type = mimetypes.guess_type(media_path)[0] or "application/octet-stream"
        total = len(data)
        range_header = request.headers.get("range")

        if range_header and range_header.startswith("bytes="):
            range_spec = range_header.replace("bytes=", "").split(",")[0]
            start_s, _, end_s = range_spec.partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total - 1
            end = min(end, total - 1)
            chunk = data[start : end + 1]
            return Response(
                content=chunk,
                status_code=206,
                media_type=content_type,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(len(chunk)),
                },
            )

        return Response(
            content=data,
            media_type=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(total),
            },
        )

    # Serve built React SPA when frontend/dist exists
    if FRONTEND_DIST.exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            api.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @api.get("/")
        async def serve_spa_root() -> FileResponse:
            return FileResponse(str(FRONTEND_DIST / "index.html"))

        @api.get("/{full_path:path}")
        async def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "apps/", "run", "docs", "openapi.json")):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = FRONTEND_DIST / full_path
            if candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return api


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
