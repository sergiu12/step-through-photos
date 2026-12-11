"""Unit tests for FastAPI Studio endpoints using the 4 realistic QA photos."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.server import create_app
from step_through_agent.tools.storage import LocalStorage


def test_full_studio_api_crud_flow(tmp_path: Path, qa_photos):
    app = create_app(storage=LocalStorage(tmp_path))
    client = TestClient(app)

    # 1. Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["ffmpeg"] is True
    assert body["models"]["nano_banana_default"] == "gemini-nano-banana-2.1"
    assert body["models"]["nano_banana_pro"] == "gemini-3-pro-image"
    assert body["models"]["omni_video"] == "gemini-omni-1.2-flash"

    # 2. Create project
    proj = client.post("/api/projects").json()
    pid = proj["id"]

    # 3. Upload all 4 realistic QA photos of Daniel
    files = [
        ("files", (item.filename, item.path.read_bytes(), "image/png"))
        for item in qa_photos
    ]
    up = client.post(f"/api/projects/{pid}/photos", files=files)
    assert up.status_code == 200
    proj = up.json()["project"]
    assert len(proj["photos"]) == 4

    # 4. Attempt generate before pinning -> must return 400
    bad_gen = client.post(f"/api/projects/{pid}/generate")
    assert bad_gen.status_code == 400
    assert "click on the person" in bad_gen.json()["detail"].lower()

    # 5. Reorder photos (swap first two, then restore)
    ids = [p["id"] for p in proj["photos"]]
    swapped = [ids[1], ids[0], ids[2], ids[3]]
    r1 = client.patch(f"/api/projects/{pid}/photos", json={"order": swapped})
    assert r1.status_code == 200
    assert [p["id"] for p in r1.json()["photos"]] == swapped

    r2 = client.patch(f"/api/projects/{pid}/photos", json={"order": ids})
    assert r2.status_code == 200
    assert [p["id"] for p in r2.json()["photos"]] == ids

    # 6. Place Daniel's pin on all 4 photos
    pins = {
        ids[i]: {"x": qa_photos[i].pin_x, "y": qa_photos[i].pin_y}
        for i in range(4)
    }
    pinned = client.patch(
        f"/api/projects/{pid}/photos",
        json={
            "pins": pins,
            "config": {
                "subject_name": "Daniel",
                "aspect_ratio": "16:9",
                "clip_duration_sec": 5,
                "nano_banana_mode": "auto",
                "style_prompt": "Natural 35mm documentary continuity",
                "enable_visual_qa": True,
            },
        },
    )
    assert pinned.status_code == 200
    assert all(p["pin"] is not None for p in pinned.json()["photos"])

    # 7. Verify media serving + HTTP Range support
    first_key = pinned.json()["photos"][0]["storage_key"]
    rel = first_key.split(f"projects/{pid}/", 1)[1]
    media_full = client.get(f"/api/projects/{pid}/media/{rel}")
    assert media_full.status_code == 200
    assert media_full.headers["content-type"] == "image/jpeg"

    media_range = client.get(
        f"/api/projects/{pid}/media/{rel}", headers={"Range": "bytes=0-1023"}
    )
    assert media_range.status_code == 206
    assert len(media_range.content) == 1024

    # 8. Verify IAP identity endpoint & user-scoped project listing
    me_local = client.get("/api/me").json()
    assert me_local["authenticated"] is False
    assert me_local["email"] == "local-dev"

    iap_headers = {"X-Goog-Authenticated-User-Email": "accounts.google.com:alice@example.com"}
    me_iap = client.get("/api/me", headers=iap_headers).json()
    assert me_iap["authenticated"] is True
    assert me_iap["email"] == "alice@example.com"
    assert me_iap["logout_url"] == "/_gcp_iap/clear_login_cookie"

    alice_proj = client.post("/api/projects", headers=iap_headers).json()
    alice_list = client.get("/api/projects", headers=iap_headers).json()
    assert [p["id"] for p in alice_list] == [alice_proj["id"]]

    local_list = client.get("/api/projects").json()
    assert pid in [p["id"] for p in local_list]
    assert alice_proj["id"] not in [p["id"] for p in local_list]
