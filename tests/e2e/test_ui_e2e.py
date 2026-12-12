"""Playwright browser end-to-end UI QA using the 4 realistic life-event photos of Daniel.

Usage:
  # Local server (mocked or live):
  BASE_URL=http://localhost:8080 uv run pytest tests/e2e/test_ui_e2e.py -v -s

  # Deployed Cloud Run with IAP:
  BASE_URL=https://<service-url> IAP_ID_TOKEN=<token> uv run pytest tests/e2e/test_ui_e2e.py -v -s
"""

from __future__ import annotations

import os

import pytest
from playwright.sync_api import sync_playwright


@pytest.mark.e2e
def test_ui_end_to_end_journey(qa_photos):
    base_url = os.getenv("BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    iap_token = os.getenv("IAP_ID_TOKEN")
    run_generate = os.getenv("E2E_RUN_GENERATE", "1") == "1"
    workflow_id = os.getenv("E2E_WORKFLOW_ID", "frozen_world_walkthrough")
    artifacts_dir = os.getenv("E2E_SAVE_ARTIFACTS_DIR")
    video_dir = os.getenv("E2E_VIDEO_DIR", ".local/qa-videos")
    os.makedirs(video_dir, exist_ok=True)

    extra_headers = {"Authorization": f"Bearer {iap_token}"} if iap_token else {}
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 1100},
            extra_http_headers=extra_headers,
            record_video_dir=video_dir,
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 1. Open Studio UI, verify v0.6.0 badge, and start a clean project via the Projects switcher
        page.goto(base_url, wait_until="networkidle")
        assert page.get_by_text("Step Through Photos").first.is_visible()
        assert "v0.6.0" in page.get_by_test_id("app-version-badge").inner_text()
        page.get_by_test_id("projects-menu-btn").click()
        page.get_by_test_id("new-project-btn").click()
        page.wait_for_timeout(300)

        # 2. Verify Sample Photos tray is visible, drag sample 1 into the workspace, then load all remaining
        page.get_by_test_id("sample-photos-tray").wait_for(state="visible", timeout=10000)
        page.get_by_test_id("sample-card-sample-01").drag_to(
            page.get_by_test_id("workspace-dropzone")
        )
        page.get_by_test_id("filmstrip-card-0").wait_for(state="visible", timeout=15000)
        # Add samples 2, 3, and 4 via the sample cards
        for sid in ("sample-02", "sample-03", "sample-04"):
            page.get_by_test_id(f"add-{sid}").click()
        page.get_by_test_id("filmstrip-card-3").wait_for(state="visible", timeout=20000)

        # 3. Verify reordering works (move photo 1 right, then move back left)
        page.get_by_test_id("move-right-0").click()
        page.wait_for_timeout(300)
        page.get_by_test_id("move-left-1").click()
        page.wait_for_timeout(300)

        # 4. Verify Direct Pair is dropped from UI, Continuous Walkthrough is active, duration > 5s allowed
        wf_btn = page.get_by_test_id(f"workflow-option-{workflow_id}")
        wf_btn.wait_for(state="visible", timeout=10000)
        wf_btn.click()
        assert page.get_by_test_id("workflow-option-direct_pair_transition").count() == 0
        assert int(page.get_by_test_id("duration-slider").get_attribute("max") or "0") >= 10
        assert page.get_by_test_id("visual-qa-toggle").is_checked()
        assert page.get_by_test_id("camera-flash-toggle").is_checked()
        page.get_by_test_id("subject-name-input").fill("Daniel")

        # 5. Click directly on Daniel in each of the 4 photos
        for idx, item in enumerate(qa_photos):
            page.get_by_test_id(f"filmstrip-card-{idx}").click()
            canvas = page.get_by_test_id("active-photo-canvas")
            canvas.wait_for(state="visible")
            box = canvas.bounding_box()
            assert box is not None and box["width"] > 50 and box["height"] > 50
            canvas.click(
                position={"x": box["width"] * item.pin_x, "y": box["height"] * item.pin_y}
            )
            page.get_by_test_id("active-subject-pin").wait_for(state="visible", timeout=5000)
            assert "Pinned" in page.get_by_test_id(f"pin-badge-{idx}").inner_text()

        # 6. Verify user identity pill, reload/reconnect persistence, estimated time & Generate CTA
        page.get_by_test_id("user-identity-pill").wait_for(state="visible", timeout=5000)
        page.reload(wait_until="networkidle")
        page.get_by_test_id("filmstrip-card-3").wait_for(state="visible", timeout=10000)
        for idx in range(4):
            assert "Pinned" in page.get_by_test_id(f"pin-badge-{idx}").inner_text()
        page.get_by_test_id("estimated-render-time").wait_for(state="visible", timeout=5000)
        gen_btn = page.get_by_test_id("generate-video-btn")
        assert gen_btn.is_enabled()

        if artifacts_dir:
            os.makedirs(artifacts_dir, exist_ok=True)
            page.screenshot(path=os.path.join(artifacts_dir, "qa_01_studio_pinned.png"), full_page=True)

        if run_generate:
            # 7. Trigger parallel generation and wait for final stitched video in Theater
            gen_btn.click()
            video = page.get_by_test_id("final-video-player")
            video.wait_for(state="visible", timeout=960000)

            # 8. Assert the HTML5 <video> element actually loads playable video frames
            page.wait_for_function(
                """() => {
                    const v = document.querySelector('[data-testid="final-video-player"]');
                    return v && v.readyState >= 2 && v.videoWidth > 0 && v.duration > 0;
                }""",
                timeout=30000,
            )
            metrics = page.evaluate(
                """() => {
                    const v = document.querySelector('[data-testid="final-video-player"]');
                    return { width: v.videoWidth, height: v.videoHeight, duration: v.duration };
                }"""
            )
            assert metrics["width"] > 0
            assert metrics["height"] > 0
            assert metrics["duration"] > 0

            if artifacts_dir:
                page.screenshot(path=os.path.join(artifacts_dir, "qa_02_theater_player.png"), full_page=True)

            # 9. Verify Download MP4 link responds with 200 video/mp4
            href = page.get_by_test_id("download-video-link").get_attribute("href")
            assert href is not None
            dl_resp = context.request.get(f"{base_url}{href}")
            assert dl_resp.status == 200
            assert "video/mp4" in dl_resp.headers.get("content-type", "")
            if artifacts_dir:
                with open(os.path.join(artifacts_dir, "qa_e2e_downloaded.mp4"), "wb") as f:
                    f.write(dl_resp.body())

        context.close()
        browser.close()

    assert not console_errors, f"Browser console errors: {console_errors}"
    assert not page_errors, f"Uncaught page errors: {page_errors}"
