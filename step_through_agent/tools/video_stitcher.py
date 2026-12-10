"""FFmpeg/FFprobe utilities for frame extraction, clip inspection, and seamless stitching."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from step_through_agent.schemas import AspectRatio

logger = logging.getLogger(__name__)

TARGET_VIDEO_SIZE: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}


@dataclass(frozen=True)
class VideoProbe:
    """Key metadata probed from a video file via ffprobe."""

    duration_sec: float
    width: int
    height: int
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    audio_codec: str | None = None


def check_ffmpeg_available() -> bool:
    """Return True if both ffmpeg and ffprobe are available on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR: {proc.stderr[-1000:]}"
        )
    return proc


def probe_video(video_path: Path) -> VideoProbe:
    """Inspect a video file using ffprobe."""
    proc = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
    )
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return VideoProbe(
        duration_sec=duration,
        width=int(v_stream.get("width", 0)) if v_stream else 0,
        height=int(v_stream.get("height", 0)) if v_stream else 0,
        has_video=v_stream is not None,
        has_audio=a_stream is not None,
        video_codec=v_stream.get("codec_name") if v_stream else None,
        audio_codec=a_stream.get("codec_name") if a_stream else None,
    )


def extract_qa_frames(video_path: Path, out_dir: Path) -> tuple[bytes, bytes, bytes]:
    """Extract (first_frame_jpg, mid_frame_jpg, last_frame_jpg) for Visual QA inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(video_path)
    mid_ts = max(0.1, info.duration_sec * 0.5)
    last_ts = max(0.0, info.duration_sec - 0.12)

    first_path = out_dir / "first.jpg"
    mid_path = out_dir / "mid.jpg"
    last_path = out_dir / "last.jpg"

    _run_cmd(["ffmpeg", "-y", "-i", str(video_path), "-frames:v", "1", "-q:v", "3", str(first_path)])
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{mid_ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(mid_path),
        ]
    )
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{last_ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(last_path),
        ]
    )
    return first_path.read_bytes(), mid_path.read_bytes(), last_path.read_bytes()


def _normalize_single_clip(
    src: Path,
    dst: Path,
    *,
    width: int,
    height: int,
    fps: int = 24,
    trim_start_frames: int = 0,
) -> None:
    """Normalize a clip to uniform H.264/AAC, 24fps, yuv420p, with optional boundary frame trim."""
    info = probe_video(src)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"fps={fps},format=yuv420p"
    )
    cmd = ["ffmpeg", "-y"]
    if trim_start_frames > 0:
        # Skip duplicate boundary frames so shared keyframes flow without stalling
        cmd.extend(["-ss", f"{trim_start_frames / fps:.4f}"])
    cmd.extend(["-i", str(src)])

    if info.has_audio:
        cmd.extend(
            [
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "192k",
                "-shortest",
                str(dst),
            ]
        )
    else:
        # Synthesize silent stereo track so concat across clips with/without audio never fails
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-vf",
                vf,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(dst),
            ]
        )
    _run_cmd(cmd)


def stitch_clips(
    clip_paths: list[Path],
    output_path: Path,
    *,
    aspect_ratio: AspectRatio = "16:9",
    fps: int = 24,
) -> VideoProbe:
    """Normalize and stitch ordered transition clips into one seamless fast-start MP4."""
    if not clip_paths:
        raise ValueError("At least one clip is required for stitching.")

    width, height = TARGET_VIDEO_SIZE[aspect_ratio]
    work_dir = output_path.parent / "_stitch_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    normalized: list[Path] = []
    for idx, clip in enumerate(clip_paths):
        norm_path = work_dir / f"norm_{idx:03d}.mp4"
        _normalize_single_clip(
            clip,
            norm_path,
            width=width,
            height=height,
            fps=fps,
            trim_start_frames=(2 if idx > 0 else 0),
        )
        normalized.append(norm_path)

    if len(normalized) == 1:
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(normalized[0]),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return probe_video(output_path)

    # Build filter_complex: frame-accurate video concat + smooth 150ms audio crossfade
    inputs: list[str] = []
    v_inputs: list[str] = []
    for i, path in enumerate(normalized):
        inputs.extend(["-i", str(path)])
        v_inputs.append(f"[{i}:v:0]")

    video_concat = f"{''.join(v_inputs)}concat=n={len(normalized)}:v=1:a=0[outv]"

    # Chain acrossfade across all audio streams so junctions never click or cut abruptly
    audio_filters: list[str] = []
    prev_a = "[0:a:0]"
    for i in range(1, len(normalized)):
        out_label = "[outa]" if i == len(normalized) - 1 else f"[a{i}]"
        audio_filters.append(f"{prev_a}[{i}:a:0]acrossfade=d=0.15:c1=tri:c2=tri{out_label}")
        prev_a = out_label

    filter_complex = ";".join([video_concat, *audio_filters])
    _run_cmd(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return probe_video(output_path)
