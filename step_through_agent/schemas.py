"""Pydantic schemas for Step Through Photos projects, workflows, scenes, keyframes, and QA."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

AspectRatio = Literal["16:9", "9:16"]
NanoBananaMode = Literal["auto", "pro"]
NanoBananaTier = Literal["none", "nano_banana_2_1", "nano_banana_pro", "nano_banana_3"]
WorkflowId = str
SceneType = Literal[
    "direct_transition",
    "photo_exit",
    "world_dissolve",
    "world_morph",
    "photo_entrance",
    "env_evolution",
    "subject_morph_arrival",
    "obstacle_exit",
]
KeyframeRole = Literal[
    "original",
    "clean_plate",
    "exit_staging",
    "entrance_staging",
    "origin_in_target_env",
]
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
    clean_plate_storage_key: str | None = None
    exit_staging_storage_key: str | None = None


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
    pose_and_anchor: str = Field(
        default="",
        description="What the person is sitting on, holding, or anchored to (e.g. wooden chair, standing on trail).",
    )
    held_props: list[str] = Field(
        default_factory=list,
        description="Hand-held or personal props belonging ONLY to the target person (e.g. wine glass, diploma, keys, backpack) that must be removed with them in clean plates.",
    )
    occlusion_behind_subject: str = Field(
        default="",
        description="What surface, furniture, or background lies directly behind the target person to reconstruct in a clean plate.",
    )
    natural_exit_direction: Literal["left", "right", "back", "foreground"] = Field(
        default="right",
        description="Clearest unobstructed architectural direction (open aisle, doorway, foreground edge) for the subject to walk away.",
    )
    natural_entry_direction: Literal["left", "right", "back", "foreground"] = Field(
        default="left",
        description="Clearest unobstructed architectural direction (corridor, open doorway, foreground walkway) for the subject to walk in.",
    )
    exit_path_description: str = Field(
        default="",
        description="Specific physically plausible exit route in this photo (e.g. 'step back from the wooden cafe chair and walk along the open foreground aisle past the left table edge', avoiding walking between seated people or into walls).",
    )
    entry_path_description: str = Field(
        default="",
        description="Specific physically plausible entry route in this photo (e.g. 'walk forward along the open white gallery corridor from the sunlit entrance on the right toward center-right').",
    )
    appearance_traits: str = Field(
        default="",
        description="Age cues, facial hair/beard, hairstyle, and clothing in this specific photo.",
    )
    seated_behind_obstacle: bool = Field(
        default=False,
        description="True when the target person is seated behind a table, counter, desk, or railing that blocks walking straight forward.",
    )
    obstacle_description: str = Field(
        default="",
        description="Specific physical obstacle in front of the subject if seated_behind_obstacle is true (e.g. 'wooden bistro dining table with plates and wine glasses').",
    )
    subject_scale_fraction: float = Field(
        default=0.5,
        ge=0.05,
        le=1.0,
        description="Approximate fraction of frame height occupied by the visible subject (used for match-cut framing).",
    )
    other_people_count: int = Field(0, ge=0)
    crowded_or_occluded: bool = Field(
        False,
        description="True when the pinned person is partially occluded or surrounded by a dense crowd.",
    )


class CleanPlateQAResult(BaseModel):
    """Automated QA verification for a Nano Banana 3 clean plate before video generation."""

    passed: bool
    subject_fully_removed: bool = True
    held_props_clean: bool = True
    bystanders_preserved: bool = True
    issues: list[str] = Field(default_factory=list)
    fix_instruction: str = ""


class SubjectProfile(BaseModel):
    """Unified visual identity profile of the target person across all photos."""

    subject_name: str = Field(default="the subject")
    identity_summary: str = Field(
        ..., description="Consistent facial and physical characteristics across photos."
    )
    evolution_summary: str = Field(
        default="",
        description="How the subject's age, beard/hair, or wardrobe evolves across the sequence.",
    )
    photos: list[PhotoAnalysis]


class PairThresholdBlueprint(BaseModel):
    """Contemplated per-pair blueprint for the signature Edge-Inward Threshold Reveal + Parallel Look Morph."""

    pair_index: int = Field(..., description="0-based index of the photo pair (Photo i -> Photo i+1).")
    origin_photo_id: str
    target_photo_id: str
    walk_direction: Literal[
        "forward_toward_camera",
        "lateral_left_to_right",
        "lateral_right_to_left",
        "diagonal_forward_left",
        "diagonal_forward_right",
        "push_forward_into_depth",
    ] = Field(
        default="forward_toward_camera",
        description="Natural walking direction that fits both photos' spatial geometry.",
    )
    camera_move: str = Field(
        ...,
        description="Matching Steadicam camera trajectory (e.g. 'smooth reverse-dolly tracking', 'lateral Steadicam truck right', 'diagonal follow-cam arc').",
    )
    enveloping_elements: str = Field(
        ...,
        description="Specific walls, floor, ceiling, foliage, lighting, and foreground surfaces of Photo i+1 that naturally envelop the frame from the outer edges inward.",
    )
    threshold_opening_motif: str = Field(
        ...,
        description="The physical doorway, archway, window, canopy gap, or natural opening through which Photo i recedes behind the walking subject.",
    )
    parallel_character_morph_beats: str = Field(
        ...,
        description="Synchronized beats describing how the subject's clothing, hair, facial hair, hat, and held props organically morph into Photo i+1's look IN PARALLEL while crossing the threshold.",
    )
    spatial_reasoning: str = Field(
        default="",
        description="Brief director contemplation of why this direction, edge-inward enveloping geometry, and threshold motif fit these two exact photos.",
    )


class ThresholdTransitionPlan(BaseModel):
    """Complete pair-by-pair transition contemplation produced by ThresholdTransitionPlannerStage."""

    overall_visual_motif: str = Field(
        default="",
        description="Cohesive visual thread unifying the threshold reveals across the full sequence.",
    )
    blueprints: list[PairThresholdBlueprint] = Field(default_factory=list)


class FramePrepDecision(BaseModel):
    """Per-photo decision on whether Nano Banana framing is needed and which tier to use."""

    photo_id: str
    needs_framing: bool = False
    tier: NanoBananaTier = "none"
    reason: str = ""
    outpaint_prompt: str = ""


class KeyframeSpec(BaseModel):
    """Specification for a Nano Banana 3 generated keyframe (clean plate, staging, or bridge)."""

    keyframe_id: str
    photo_id: str
    origin_photo_id: str | None = None
    role: KeyframeRole
    label: str
    edit_prompt: str = Field(
        ..., description="Exact Nano Banana 3 prompt to create this keyframe while locking bystanders."
    )
    storage_key: str | None = None
    model_used: str | None = None


class PairPlan(BaseModel):
    """Choreography plan for animating one scene (generalized across direct & multi-scene workflows)."""

    pair_index: int
    scene_type: SceneType = "direct_transition"
    title: str = ""
    origin_photo_id: str
    target_photo_id: str
    start_keyframe_id: str | None = None
    end_keyframe_id: str | None = None
    start_frame_label: str = ""
    end_frame_label: str = ""
    still_world_lock: bool = False
    recommended_duration_sec: int | None = Field(
        default=None,
        ge=3,
        le=12,
        description="Adaptive per-scene duration (e.g. 4s for obstacle_exit, 6-8s for world_morph).",
    )
    origin_motion: str = Field(
        ..., description="How the pointed person animates naturally inside the start frame."
    )
    transition_action: str = Field(
        ..., description="How the person and camera transition toward the end frame."
    )
    target_arrival: str = Field(
        ..., description="How the person settles naturally into the exact pose of the end frame."
    )
    audio_direction: str = Field(
        default="Natural ambient soundscape bridging both locations smoothly."
    )
    video_prompt: str = Field(
        ..., description="Complete, vivid Omni 1.2 first-to-last-frame prompt."
    )


class StoryboardPlan(BaseModel):
    """Complete generation plan emitted by the active workflow's Director agent."""

    workflow_id: WorkflowId = "direct_pair_transition"
    story_summary: str = ""
    frame_decisions: list[FramePrepDecision] = Field(default_factory=list)
    keyframe_specs: list[KeyframeSpec] = Field(default_factory=list)
    pair_plans: list[PairPlan]


class BridgeKeyframeQAResult(BaseModel):
    """Structured Gemini 4 Neon audit of a Nano Banana 3 origin-in-target bridge keyframe."""

    passed: bool
    origin_character_and_outfit_preserved: bool = True
    target_environment_and_empty_spot_accurate: bool = True
    facing_forward_natural_stride: bool = True
    single_subject_no_duplicate: bool = True
    issues: list[str] = Field(default_factory=list)
    fix_instruction: str = ""


class ClipQAResult(BaseModel):
    """Full-video QA assessment of a generated Omni 1.2 clip with numeric score for Best-of-N."""

    pair_index: int
    passed: bool
    quality_score: float = Field(
        default=7.0,
        ge=0.0,
        le=10.0,
        description="Overall clip quality score (0-10) used to retain the best attempt across retries.",
    )
    start_frame_matches: bool = True
    end_frame_matches: bool = True
    natural_action_and_path: bool = True
    no_backward_or_oscillating_motion: bool = True
    no_obstacle_clipping: bool = True
    camera_follows_subject: bool = True
    clean_morph_not_dissolve: bool = True
    edge_inward_threshold_reveal: bool = True
    consistent_grounded_style: bool = True
    clean_phase_separation: bool = True
    subject_animated_correctly: bool = True
    world_remained_still: bool = True
    issues: list[str] = Field(default_factory=list)
    refined_prompt_hint: str = ""


class HolisticVideoReview(BaseModel):
    """Post-stitch full-film critique by Gemini 4 Neon to catch cross-clip inconsistencies."""

    overall_score: float = Field(..., ge=0.0, le=10.0)
    passed: bool
    weakest_scene_index: int | None = Field(
        default=None,
        description="0-based scene index of the single weakest outlier clip to regenerate, or null if none.",
    )
    cross_clip_issues: list[str] = Field(default_factory=list)
    targeted_rewrite_instruction: str = Field(
        default="",
        description="Strictly positive filmmaking instruction to fix the weakest scene and harmonize its style with the rest of the film.",
    )


class PairProgress(BaseModel):
    """Live status of one parallel scene/pair transition."""

    pair_index: int
    scene_type: SceneType = "direct_transition"
    title: str = ""
    origin_photo_id: str
    target_photo_id: str
    start_frame_key: str | None = None
    end_frame_key: str | None = None
    start_frame_label: str = ""
    end_frame_label: str = ""
    status: PairStatus = "queued"
    nano_banana_model: str | None = None
    omni_model: str | None = None
    clip_storage_key: str | None = None
    duration_sec: float | None = None
    qa_passed: bool | None = None
    qa_notes: str | None = None
    error: str | None = None


class WorkflowMetadata(BaseModel):
    """Public metadata describing a registered generation workflow."""

    id: str
    name: str
    tagline: str
    description: str
    image_model: str
    video_model: str
    supports_multi_scene: bool = False
    visible_in_ui: bool = True
    stages: list[str] = Field(default_factory=list)


class GenerationConfig(BaseModel):
    """User-configurable generation options."""

    workflow_id: WorkflowId = "frozen_world_walkthrough"
    subject_name: str = Field(default="", max_length=60)
    aspect_ratio: AspectRatio = "16:9"
    clip_duration_sec: int = Field(default=6, ge=3, le=12)
    nano_banana_mode: NanoBananaMode = "auto"
    style_prompt: str = Field(default="", max_length=400)
    enable_visual_qa: bool = True
    include_world_dissolve_bridge: bool = True
    enable_camera_flash: bool = True


class ProjectState(BaseModel):
    """Full persisted state of a Step Through Photos project."""

    id: str
    name: str = ""
    owner_email: str = "local-dev"
    updated_at: float | None = None
    status: JobStatus = "draft"
    config: GenerationConfig = Field(default_factory=GenerationConfig)
    photos: list[PhotoItem] = Field(default_factory=list)
    subject_profile: SubjectProfile | None = None
    threshold_plan: ThresholdTransitionPlan | None = None
    storyboard: StoryboardPlan | None = None
    pairs: list[PairProgress] = Field(default_factory=list)
    final_video_key: str | None = None
    final_duration_sec: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    elapsed_sec: float | None = None
    estimated_total_sec: float | None = None
    stalled: bool = False
    error: str | None = None
    activity_log: list[str] = Field(default_factory=list)


def estimate_pipeline_duration_sec(
    num_photos: int,
    config: GenerationConfig,
    *,
    max_parallel_clips: int = 4,
) -> float:
    """Estimate end-to-end wall-clock runtime (seconds) from empirical Vertex AI timings."""
    if num_photos < 2:
        return 0.0
    parallel = max(1, max_parallel_clips)
    num_pairs = num_photos - 1
    is_frozen = config.workflow_id == "frozen_world_walkthrough"

    analyze_sec = 10.0 + 2.0 * num_photos
    direct_sec = 10.0

    if is_frozen:
        num_bridge_kfs = num_pairs if config.include_world_dissolve_bridge else 0
        prep_sec = (
            math.ceil(num_bridge_kfs / parallel) * (36.0 if config.enable_visual_qa else 26.0)
            if num_bridge_kfs
            else 6.0
        )
        scenes_per_pair = 2 if config.include_world_dissolve_bridge else 1
    else:
        prep_sec = 10.0
        scenes_per_pair = 1

    total_scenes = num_pairs * scenes_per_pair
    clip_waves = math.ceil(total_scenes / parallel)
    per_wave_sec = 115.0 if config.enable_visual_qa else 90.0
    video_sec = clip_waves * per_wave_sec
    stitch_sec = 6.0 + 1.5 * total_scenes

    return round(analyze_sec + direct_sec + prep_sec + video_sec + stitch_sec, 1)
