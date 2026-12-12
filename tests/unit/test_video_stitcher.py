"""Unit tests for FFmpeg video stitching and QA frame extraction."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

from PIL import Image, ImageStat

from step_through_agent.tools.video_stitcher import (
    check_ffmpeg_available,
    extract_qa_frames,
    generate_camera_flash_clip,
    probe_video,
    stitch_clips,
)


def _make_synthetic_clip(path: Path, color: str, duration: float = 1.5, with_audio: bool = True) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=640x360:r=24:d={duration}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)])
    else:
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    subprocess.run(cmd, check=True, capture_output=True)


def test_ffmpeg_available():
    assert check_ffmpeg_available()


def test_stitch_three_clips_mixed_audio_and_extract_qa_frames(tmp_path: Path):
    clips = [
        tmp_path / "pair_0.mp4",
        tmp_path / "pair_1.mp4",
        tmp_path / "pair_2.mp4",
    ]
    _make_synthetic_clip(clips[0], "red", duration=1.5, with_audio=True)
    _make_synthetic_clip(clips[1], "green", duration=1.5, with_audio=False)
    _make_synthetic_clip(clips[2], "blue", duration=1.5, with_audio=True)

    output = tmp_path / "final.mp4"
    probe = stitch_clips(clips, output, aspect_ratio="16:9", fps=24)

    assert output.exists()
    assert probe.has_video is True
    assert probe.has_audio is True
    assert probe.width == 1280
    assert probe.height == 720
    assert probe.video_codec == "h264"
    assert probe.audio_codec == "aac"
    # 3 * 1.5s minus 4 velocity-matched boundary trims (4 frames each = 0.67s) -> ~3.83s
    assert 3.6 <= probe.duration_sec <= 4.1

    first_jpg, mid_jpg, last_jpg = extract_qa_frames(output, tmp_path / "frames")
    assert len(first_jpg) > 1000
    assert len(mid_jpg) > 1000
    assert len(last_jpg) > 1000
    assert probe_video(output).duration_sec == probe.duration_sec


def test_generate_camera_flash_clip_and_stitch_with_flashes(tmp_path: Path, qa_photos):
    """Verify deterministic camera flash peaks near white, decays to the real photo, and has shutter audio."""
    photo_0 = qa_photos[0].path
    photo_1 = qa_photos[1].path

    flash_mp4 = tmp_path / "flash_0.mp4"
    generate_camera_flash_clip(photo_0, flash_mp4, aspect_ratio="16:9", fps=24)

    flash_probe = probe_video(flash_mp4)
    assert flash_probe.has_video is True
    assert flash_probe.has_audio is True
    assert flash_probe.width == 1280
    assert flash_probe.height == 720
    assert 0.28 <= flash_probe.duration_sec <= 0.45

    # Extract peak flash frame (frame index 1 -> ~0.042s) and settled real photo frame (~0.40s)
    peak_jpg = tmp_path / "peak.jpg"
    settled_jpg = tmp_path / "settled.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(flash_mp4),
            "-vf",
            "select=eq(n\\,1)",
            "-frames:v",
            "1",
            str(peak_jpg),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(flash_mp4),
            "-vf",
            "select=eq(n\\,6)",
            "-frames:v",
            "1",
            str(settled_jpg),
        ],
        check=True,
        capture_output=True,
    )

    with Image.open(io.BytesIO(peak_jpg.read_bytes())) as peak_img:
        peak_luma = ImageStat.Stat(peak_img.convert("L")).mean[0]
    with Image.open(io.BytesIO(settled_jpg.read_bytes())) as settled_img:
        settled_luma = ImageStat.Stat(settled_img.convert("L")).mean[0]

    assert peak_luma > 225.0, f"Expected bright white flash peak (>225), got {peak_luma:.1f}"
    assert settled_luma < peak_luma - 40.0

    # Stitch 2 clips with deterministic flashes at start (photo_0) and end of clip 1 (photo_1)
    clips = [tmp_path / "c0.mp4", tmp_path / "c1.mp4"]
    _make_synthetic_clip(clips[0], "navy", duration=1.2, with_audio=True)
    _make_synthetic_clip(clips[1], "darkgreen", duration=1.2, with_audio=True)

    stitched_out = tmp_path / "stitched_with_flashes.mp4"
    probe = stitch_clips(
        clips,
        stitched_out,
        aspect_ratio="16:9",
        fps=24,
        flash_before_first_photo=photo_0,
        flash_after_clip_indices={1: photo_1},
    )
    assert probe.has_video and probe.has_audio
    assert probe.width == 1280 and probe.height == 720
    # 2 * 1.2s (minus 4-frame internal trim) + 2 * 0.33s flash = ~2.7s
    assert probe.duration_sec >= 2.3
