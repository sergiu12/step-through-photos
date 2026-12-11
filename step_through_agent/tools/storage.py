"""Pluggable storage backend supporting local filesystem (dev) and GCS (Cloud Run)."""

from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from step_through_agent.config import Settings, get_settings


class StorageBackend(ABC):
    """Abstract binary & JSON object storage for project artifacts."""

    @abstractmethod
    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Store raw bytes under `key` and return `key`."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Read raw bytes stored under `key`."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if `key` exists."""

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List stored object keys beginning with `prefix`."""

    def write_json(self, key: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        return self.write_bytes(key, raw, content_type="application/json")

    def read_json(self, key: str) -> dict[str, Any]:
        return json.loads(self.read_bytes(key).decode("utf-8"))

    def materialize_to_path(self, key: str, dest_dir: Path) -> Path:
        """Write `key` to a local file inside `dest_dir` (for ffmpeg) and return its path."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        local_path = dest_dir / Path(key).name
        local_path.write_bytes(self.read_bytes(key))
        return local_path


class LocalStorage(StorageBackend):
    """Zero-config local filesystem storage under `base_dir`."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        clean = key.lstrip("/")
        resolved = (self.base_dir / clean).resolve()
        if not str(resolved).startswith(str(self.base_dir)):
            raise ValueError(f"Invalid storage key outside base dir: {key}")
        return resolved

    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def read_bytes(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.exists():
            raise FileNotFoundError(f"Storage object not found: {key}")
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def list_keys(self, prefix: str = "") -> list[str]:
        clean = prefix.lstrip("/")
        root = (self.base_dir / clean).resolve() if clean else self.base_dir
        if not root.exists():
            return []
        keys: list[str] = []
        for path in root.rglob("*"):
            if path.is_file():
                keys.append(path.relative_to(self.base_dir).as_posix())
        return sorted(keys)


class GCSStorage(StorageBackend):
    """Google Cloud Storage backend for durable Cloud Run deployments."""

    def __init__(self, bucket_name: str, prefix: str = "step-through-photos") -> None:
        from google.cloud import storage

        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        self.prefix = prefix.strip("/")

    def _blob_name(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def write_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        blob = self.bucket.blob(self._blob_name(key))
        blob.upload_from_string(data, content_type=content_type)
        return key

    def read_bytes(self, key: str) -> bytes:
        blob = self.bucket.blob(self._blob_name(key))
        if not blob.exists():
            raise FileNotFoundError(f"GCS object not found: gs://{self.bucket.name}/{blob.name}")
        return blob.download_as_bytes()

    def exists(self, key: str) -> bool:
        return self.bucket.blob(self._blob_name(key)).exists()

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._blob_name(prefix)
        strip_prefix = f"{self.prefix}/" if self.prefix else ""
        keys: list[str] = []
        for blob in self.bucket.list_blobs(prefix=full_prefix):
            name = blob.name
            if strip_prefix and name.startswith(strip_prefix):
                name = name[len(strip_prefix) :]
            keys.append(name)
        return sorted(keys)


def create_storage(settings: Settings | None = None) -> StorageBackend:
    """Return GCSStorage when `GCS_BUCKET` is configured, else LocalStorage."""
    cfg = settings or get_settings()
    if cfg.gcs_bucket:
        return GCSStorage(cfg.gcs_bucket)
    data_dir = cfg.local_data_dir or os.path.join(tempfile.gettempdir(), "step-through-photos")
    return LocalStorage(data_dir)
