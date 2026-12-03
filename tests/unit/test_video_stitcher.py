"""Unit tests for FFmpeg video stitching and QA frame extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path

from step_through_agent.tools.video_stitcher import (
    check_ffmpeg_available,
    extract_qa_frames,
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
    # 3 * 1.5s minus 2 boundary frames (~0.08s)
    assert 4.1 <= probe.duration_sec <= 4.7

    first_jpg, mid_jpg, last_jpg = extract_qa_frames(output, tmp_path / "frames")
    assert len(first_jpg) > 1000
    assert len(mid_jpg) > 1000
    assert len(last_jpg) > 1000
    assert probe_video(output).duration_sec == probe.duration_sec
