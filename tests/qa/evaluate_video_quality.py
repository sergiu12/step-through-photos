"""Automated Video Quality Evaluator (FFprobe + Contact Sheet + Gemini 4 Neon Rubric).

Usage:
  uv run python tests/qa/evaluate_video_quality.py path/to/final.mp4 \
      --workflow frozen_world_walkthrough \
      --min-score 7.0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from google.genai import types
from pydantic import BaseModel, Field

from step_through_agent.config import get_settings
from step_through_agent.tools.genai_client import create_genai_client
from step_through_agent.tools.video_stitcher import probe_video


class VideoQualityReport(BaseModel):
    """Structured rubric report produced by Gemini 4 Neon."""

    workflow_id: str
    subject_isolation_score: float = Field(
        ..., ge=0.0, le=10.0, description="Is ONLY the target person moving in frozen-world scenes?"
    )
    entrance_exit_fidelity_score: float = Field(
        ..., ge=0.0, le=10.0, description="Clean-plate emptiness, natural entry/exit, exact pose arrival."
    )
    identity_evolution_score: float = Field(
        ..., ge=0.0, le=10.0, description="Facial identity lock & smooth natural age/beard/outfit evolution."
    )
    stitch_and_motion_smoothness_score: float = Field(
        ..., ge=0.0, le=10.0, description="Freedom from freezes, morph artifacts, or jarring cuts."
    )
    audio_coherence_score: float = Field(
        ..., ge=0.0, le=10.0, description="Synchronized scene-matched audio & smooth crossfades."
    )
    overall_score: float = Field(..., ge=0.0, le=10.0)
    passed: bool
    strengths: list[str] = Field(default_factory=list)
    defects: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


def render_contact_sheet(video_path: Path, out_png: Path, frames: int = 9) -> Path:
    """Render a 3x3 visual contact sheet across the full video duration."""
    probe = probe_video(video_path)
    fps_expr = f"{frames}/{max(probe.duration_sec, 1.0):.2f}"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps_expr},scale=426:240,tile=3x3",
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
        capture_output=True,
    )
    return out_png


def evaluate_video(
    video_path: Path,
    *,
    workflow_id: str = "frozen_world_walkthrough",
    min_score: float = 7.0,
) -> VideoQualityReport:
    """Evaluate technical specs + multimodal visual/audio quality via Gemini 4 Neon."""
    probe = probe_video(video_path)
    if not probe.has_video or probe.width <= 0 or probe.duration_sec <= 0:
        raise ValueError(f"Invalid video file: {probe}")

    settings = get_settings()
    client = create_genai_client(settings)

    rubric_prompt = (
        f"You are a film QA evaluator grading a '{workflow_id}' multi-scene video.\n"
        "Watch the entire video carefully (including audio) and score each rubric dimension from 0 to 10:\n"
        "1. subject_isolation_score: In photo scenes, is the pinned person the ONLY one moving while "
        "bystanders and background remain frozen/still like a living photograph? (For direct_pair_transition, grade subject prominence.)\n"
        "2. entrance_exit_fidelity_score: Does the subject exit and enter each scene along natural, unobstructed "
        "walkways/aisles with continuous camera tracking (never teleporting or squeezing through people), "
        "settling cleanly into each real input photograph punctuated by a bright camera flash?\n"
        "3. identity_evolution_score: Is the subject's face unmistakably the same person throughout, morphing "
        "naturally in clothing/hair/beard/props across environments without swapping identities?\n"
        "4. stitch_and_motion_smoothness_score: Are 3D environment morphs, camera flashes, and stitch junctions "
        "smooth and cinematic without jarring freezes or warped props?\n"
        "5. audio_coherence_score: Does the synchronized audio (ambient room tone, footsteps, shutter clicks on flashes) "
        "match each environment with smooth crossfades?\n"
        f"Set `passed = true` if `overall_score >= {min_score}` and there are no severe visual defects.\n"
        "Return ONLY valid JSON matching the VideoQualityReport schema."
    )

    resp = client.models.generate_content(
        model=settings.reasoning_model,
        contents=[
            types.Part(text=rubric_prompt),
            types.Part.from_bytes(data=video_path.read_bytes(), mime_type="video/mp4"),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VideoQualityReport,
            temperature=0.1,
        ),
    )
    report = VideoQualityReport.model_validate_json(resp.text)
    report.workflow_id = workflow_id
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Step Through Photos video quality.")
    parser.add_argument("video", type=Path, help="Path to generated MP4 file")
    parser.add_argument("--workflow", default="frozen_world_walkthrough")
    parser.add_argument("--min-score", type=float, default=7.0)
    parser.add_argument("--contact-sheet", type=Path, default=None)
    args = parser.parse_args()

    probe = probe_video(args.video)
    print(
        f"FFprobe: {probe.duration_sec:.2f}s | {probe.width}x{probe.height} | "
        f"video={probe.video_codec} | audio={probe.audio_codec}"
    )
    if args.contact_sheet:
        render_contact_sheet(args.video, args.contact_sheet)
        print(f"Contact sheet saved to {args.contact_sheet}")

    report = evaluate_video(args.video, workflow_id=args.workflow, min_score=args.min_score)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.passed and report.overall_score >= args.min_score else 1


if __name__ == "__main__":
    sys.exit(main())
