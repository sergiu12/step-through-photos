"""Pydantic schemas for Step Through Photos projects, pins, pair plans, and QA results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AspectRatio = Literal["16:9", "9:16"]
NanoBananaMode = Literal["auto", "pro"]
NanoBananaTier = Literal["none", "nano_banana_2_1", "nano_banana_pro"]
PairStatus = Literal[
    "queued",
    "framing",
    "generating",
    "qa_checking",
    "retrying",
    "ready",
    "failed",
]
JobStatus = Literal[
    "draft",
    "analyzing",
    "directing",
    "preparing_frames",
    "generating_clips",
    "qa_checking",
    "stitching",
    "completed",
    "failed",
]


class SubjectPin(BaseModel):
    """Normalized (0.0-1.0) coordinate pointing to the target person in a photo."""

    x: float = Field(..., ge=0.0, le=1.0, description="Horizontal position (0=left, 1=right)")
    y: float = Field(..., ge=0.0, le=1.0, description="Vertical position (0=top, 1=bottom)")


class PhotoItem(BaseModel):
    """Metadata for an uploaded photo in the user's ordered sequence."""

    id: str
    filename: str
    storage_key: str
    width: int
    height: int
    order_index: int = 0
    pin: SubjectPin | None = None
    prepared_storage_key: str | None = None
    prepared_model_used: str | None = None


class PhotoAnalysis(BaseModel):
    """Vision analysis for one photo produced by SubjectAnalyzerAgent."""

    photo_id: str
    order_index: int
    person_description: str = Field(
        ..., description="Appearance, outfit, pose, and screen position of the pinned person."
    )
    scene_description: str = Field(
        ..., description="Setting, lighting, background people, and atmosphere."
    )
    other_people_count: int = Field(0, ge=0)
    crowded_or_occluded: bool = Field(
        False,
        description="True when the pinned person is partially occluded or surrounded by a dense crowd.",
    )


class SubjectProfile(BaseModel):
    """Unified visual identity profile of the target person across all photos."""

    subject_name: str = Field(default="the subject")
    identity_summary: str = Field(
        ..., description="Consistent facial and physical characteristics across photos."
    )
    photos: list[PhotoAnalysis]


class FramePrepDecision(BaseModel):
    """Per-photo decision on whether Nano Banana framing is needed and which tier to use."""

    photo_id: str
    needs_framing: bool = False
    tier: NanoBananaTier = "none"
    reason: str = ""
    outpaint_prompt: str = ""


class PairPlan(BaseModel):
    """Choreography plan for animating one photo pair (origin -> target)."""

    pair_index: int
    origin_photo_id: str
    target_photo_id: str
    origin_motion: str = Field(
        ..., description="How the pointed person animates naturally inside the origin photo."
    )
    transition_action: str = Field(
        ..., description="How the person and camera transition from the origin scene to the target scene."
    )
    target_arrival: str = Field(
        ..., description="How the person settles naturally into the exact pose of the target photo."
    )
    audio_direction: str = Field(
        default="Natural ambient soundscape bridging both locations smoothly."
    )
    video_prompt: str = Field(
        ..., description="Complete, vivid Omni 1.2 first-to-last-frame prompt."
    )


class StoryboardPlan(BaseModel):
    """Complete generation plan emitted by TransitionDirectorAgent."""

    frame_decisions: list[FramePrepDecision]
    pair_plans: list[PairPlan]


class ClipQAResult(BaseModel):
    """Visual QA assessment of a generated transition clip."""

    pair_index: int
    passed: bool
    start_frame_matches: bool = True
    end_frame_matches: bool = True
    subject_animated_correctly: bool = True
    issues: list[str] = Field(default_factory=list)
    refined_prompt_hint: str = ""


class PairProgress(BaseModel):
    """Live status of one parallel photo-pair transition."""

    pair_index: int
    origin_photo_id: str
    target_photo_id: str
    status: PairStatus = "queued"
    nano_banana_model: str | None = None
    omni_model: str | None = None
    clip_storage_key: str | None = None
    duration_sec: float | None = None
    qa_passed: bool | None = None
    qa_notes: str | None = None
    error: str | None = None


class GenerationConfig(BaseModel):
    """User-configurable generation options."""

    subject_name: str = Field(default="", max_length=60)
    aspect_ratio: AspectRatio = "16:9"
    clip_duration_sec: int = Field(default=5, ge=3, le=10)
    nano_banana_mode: NanoBananaMode = "auto"
    style_prompt: str = Field(default="", max_length=400)
    enable_visual_qa: bool = True


class ProjectState(BaseModel):
    """Full persisted state of a Step Through Photos project."""

    id: str
    status: JobStatus = "draft"
    config: GenerationConfig = Field(default_factory=GenerationConfig)
    photos: list[PhotoItem] = Field(default_factory=list)
    subject_profile: SubjectProfile | None = None
    storyboard: StoryboardPlan | None = None
    pairs: list[PairProgress] = Field(default_factory=list)
    final_video_key: str | None = None
    final_duration_sec: float | None = None
    error: str | None = None
    activity_log: list[str] = Field(default_factory=list)
