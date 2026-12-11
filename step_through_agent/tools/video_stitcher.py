"""FFmpeg/FFprobe utilities for frame extraction, deterministic camera flash, and seamless stitching."""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps

from step_through_agent.schemas import AspectRatio

logger = logging.getLogger(__name__)

TARGET_VIDEO_SIZE: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}

# Deterministic 10-frame (0.42s @ 24fps) photographic camera strobe flash envelope:
# Crisp 3-frame strobe peak -> fast specular decay -> tack-sharp hold on the exact real photo
CAMERA_FLASH_ENVELOPE: tuple[float, ...] = (
    0.78,  # Frame 0: instant strobe trigger (synced with shutter click)
    1.00,  # Frame 1: blinding peak photographic strobe flash
    0.92,  # Frame 2: high-energy strobe sustain (unmistakable across every player)
    0.65,  # Frame 3: rapid specular decay
    0.38,  # Frame 4: warm optical bloom afterglow
    0.16,  # Frame 5: subtle highlight tail
    0.00,  # Frame 6: crisp real input photograph hold
    0.00,  # Frame 7: crisp real input photograph hold
    0.00,  # Frame 8: crisp real input photograph hold
    0.00,  # Frame 9: crisp real input photograph hold
)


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


def _build_radial_flash_mask(width: int, height: int) -> Image.Image:
    """Create a soft radial speedlight hotspot mask (brightest near upper-center, soft vignette)."""
    small_w, small_h = 160, max(90, int(160 * height / width))
    cx, cy = small_w * 0.5, small_h * 0.44
    max_r = math.hypot(small_w * 0.65, small_h * 0.65)
    pixels = bytearray(small_w * small_h)
    idx = 0
    for y in range(small_h):
        dy = y - cy
        for x in range(small_w):
            dist = math.hypot(x - cx, dy) / max_r
            # Bright center (1.0) fading smoothly to warm ambient edge (0.68)
            val = max(0.68, min(1.0, 1.0 - 0.32 * (dist**1.6)))
            pixels[idx] = int(val * 255)
            idx += 1
    mask = Image.frombytes("L", (small_w, small_h), bytes(pixels))
    return mask.resize((width, height), Image.Resampling.BILINEAR)


def generate_camera_flash_clip(
    photo_path: Path,
    output_path: Path,
    *,
    aspect_ratio: AspectRatio = "16:9",
    fps: int = 24,
) -> Path:
    """Deterministically render a realistic 0.50s camera-flash + shutter-click MP4 from a real photo.

    Uses Pillow to composite a radial speedlight white flash bloom & highlight overexposure
    envelope over the exact real input photograph, followed by a brief crisp hold on the
    unaltered real photograph, paired with a synthesized FFmpeg mechanical shutter-click sound.
    """
    width, height = TARGET_VIDEO_SIZE[aspect_ratio]
    frames_dir = output_path.parent / f"_flash_frames_{output_path.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(photo_path) as raw:
        base = ImageOps.pad(
            raw.convert("RGB"),
            (width, height),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
        )

    # Precompute bloom layer (blurred bright highlights) and pure-white speedlight layer
    white_layer = Image.new("RGB", (width, height), (255, 255, 255))
    warm_white = Image.new("RGB", (width, height), (255, 252, 245))
    radial_mask = _build_radial_flash_mask(width, height)
    bloom_base = base.filter(ImageFilter.GaussianBlur(radius=max(6, width // 64)))

    for frame_idx, intensity in enumerate(CAMERA_FLASH_ENVELOPE):
        if intensity <= 0.0:
            frame = base
        else:
            # Photographic additive/screen strobe: pushes exposure & specular highlights
            # organically without milky flat white lifting of deep shadows.
            overexposed = ImageEnhance.Brightness(base).enhance(1.0 + intensity * 2.2)
            overexposed = ImageEnhance.Contrast(overexposed).enhance(1.0 + intensity * 0.35)
            bloom_strength = ImageEnhance.Brightness(bloom_base).enhance(intensity * 1.35)
            strobed = ImageChops.screen(overexposed, bloom_strength)
            # Radial speedlight hotspot bloom (strongest on the 3 peak strobe frames)
            hotspot_alpha = radial_mask.point(
                lambda p, k=intensity: min(255, int(p * (k**1.35) * 0.92))
            )
            flash_tint = white_layer if intensity >= 0.85 else warm_white
            frame = Image.composite(flash_tint, strobed, hotspot_alpha)

        frame.save(frames_dir / f"frame_{frame_idx:03d}.png", format="PNG")

    duration_sec = len(CAMERA_FLASH_ENVELOPE) / fps
    # Synthesize a crisp mechanical camera shutter click (two-curtain transient at 0.015s & 0.065s)
    # using pure FFmpeg lavfi audio filters — zero external asset files required.
    shutter_audio_expr = (
        f"anoisesrc=d={duration_sec:.3f}:c=white:r=48000:a=0.7,"
        "highpass=f=1400,lowpass=f=9000,"
        "volume='if(between(t,0.010,0.026), 1.0*exp(-180*(t-0.010)), "
        "if(between(t,0.062,0.076), 0.55*exp(-220*(t-0.062)), 0))':eval=frame,"
        "aformat=channel_layouts=stereo"
    )

    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%03d.png"),
            "-f",
            "lavfi",
            "-i",
            shutter_audio_expr,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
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
            "-shortest",
            str(output_path),
        ]
    )
    return output_path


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
    flash_before_first_photo: Path | None = None,
    flash_after_clip_indices: dict[int, Path] | None = None,
) -> VideoProbe:
    """Normalize and stitch ordered transition clips into one seamless fast-start MP4.

    When `flash_before_first_photo` or `flash_after_clip_indices` are provided, deterministically
    renders and splices crisp 0.50s camera-flash + shutter-click beats built directly from the
    corresponding real input photographs.
    """
    if not clip_paths:
        raise ValueError("At least one clip is required for stitching.")

    width, height = TARGET_VIDEO_SIZE[aspect_ratio]
    work_dir = output_path.parent / "_stitch_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    flash_after = flash_after_clip_indices or {}

    segments: list[Path] = []

    if flash_before_first_photo is not None:
        start_flash = generate_camera_flash_clip(
            flash_before_first_photo,
            work_dir / "flash_start.mp4",
            aspect_ratio=aspect_ratio,
            fps=fps,
        )
        segments.append(start_flash)

    for idx, clip in enumerate(clip_paths):
        norm_path = work_dir / f"norm_{idx:03d}.mp4"
        # Trim 2 duplicate boundary frames when flowing directly from a prior Omni clip
        prev_was_flash = (idx == 0 and flash_before_first_photo is not None) or (
            (idx - 1) in flash_after
        )
        _normalize_single_clip(
            clip,
            norm_path,
            width=width,
            height=height,
            fps=fps,
            trim_start_frames=(0 if (idx == 0 or prev_was_flash) else 2),
        )
        segments.append(norm_path)

        if idx in flash_after:
            flash_clip = generate_camera_flash_clip(
                flash_after[idx],
                work_dir / f"flash_after_{idx:03d}.mp4",
                aspect_ratio=aspect_ratio,
                fps=fps,
            )
            segments.append(flash_clip)

    if len(segments) == 1:
        _run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(segments[0]),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return probe_video(output_path)

    # Build filter_complex with ZERO A/V drift:
    # Apply tiny 15ms duration-preserving audio micro-fades on each segment, then concat
    # video & audio together (`concat=n=K:v=1:a=1`) so shutter clicks stay locked to the exact flash frame!
    inputs: list[str] = []
    audio_prep_filters: list[str] = []
    concat_pairs: list[str] = []
    for i, path in enumerate(segments):
        inputs.extend(["-i", str(path)])
        seg_dur = max(0.05, probe_video(path).duration_sec)
        fade_out_start = max(0.0, seg_dur - 0.015)
        audio_prep_filters.append(
            f"[{i}:a:0]afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_start:.4f}:d=0.015[af{i}]"
        )
        concat_pairs.append(f"[{i}:v:0][af{i}]")

    concat_filter = f"{''.join(concat_pairs)}concat=n={len(segments)}:v=1:a=1[outv][outa]"
    filter_complex = ";".join([*audio_prep_filters, concat_filter])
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
