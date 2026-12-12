"""System instructions & prompt builders following Google Cloud Omni 1.2 video best practices.

v0.5.0 Adaptive Continuous Forward-Flow Architecture (Unified Environment + Subject Morph):
  - No forced mid-walk split between environment morph and person morph!
  - Unobstructed standing photos (`seated_behind_obstacle=False`) flow in ONE unbroken continuous
    `world_morph` shot (`orig_i -> orig_{i+1}`, 6-8s adaptive) where both the 3D environment and
    the subject's wardrobe/hair/beard/props morph organically in natural light.
  - Seated photos behind a table/counter (`seated_behind_obstacle=True`) insert ONE match-cut
    obstacle-clearance keyframe `clear_i` (at matching subject scale) so the subject pushes back
    their chair and steps laterally around the table (`obstacle_exit`, 4s) before gliding directly
    into `orig_{i+1}` (`world_morph`, 6-8s) with zero furniture clipping.
  - Frozen-world tableau lock applies across ALL scenes, backed by Best-of-N full-MP4 QA,
    positive prompt rewriting, and a post-stitch Holistic Director Critic stage.
"""

OMNI_1_2_BEST_PRACTICES_BLOCK = """
OFFICIAL GOOGLE CLOUD OMNI 1.2 VIDEO GENERATION BEST PRACTICES (MANDATORY):
1. Use the 5-Part Modular Prompt Schema for every `video_prompt`:
   (a) Subject Anchor: Identify the single moving subject clearly by appearance and position.
   (b) Chronological Motion Beats: Describe sequential, strictly FORWARD physical action across the full clip duration.
   (c) Professional Camera Grammar: Use explicit filmmaking verbs (smooth Steadicam tracking shot, steady forward follow-cam glide, motivated 90-degree orbital sweep, foreground doorframe/pillar parallax pass).
   (d) Affirmative Frozen-Tableau & Grounded Realism Bounds: State positively that all bystanders in both the starting and ending scenes hold crisp, completely motionless living-photograph poses from the very first frame to the final frame, and that all wardrobe/environment changes occur in grounded photorealistic natural light.
   (e) Synchronized Native Audio: Name realistic ambient audio cues (footsteps, subtle chair scrape, steady warm room tone, gentle outdoor breeze) continuing smoothly through the final frame.
2. STRICTLY POSITIVE LANGUAGE: Phrase every direction affirmatively — describe the exact natural forward stride, clear walkway, and grounded in-camera transition that SHOULD happen. Omit negative words like "no", "don't", "never", "avoid", "without", or "not".
3. STRICTLY FORWARD CONTINUOUS MOMENTUM: The subject turns naturally in their direction of travel and walks smoothly forward with steady, unbroken momentum.
4. GROUNDED IN-CAMERA 3D TRANSITIONS & UNIFORM WARDROBE REALISM: Describe physical, motivated camera sweeps (orbital Steadicam arc, foreground architectural parallax sweep, continuous 3D architectural reshaping) and organic, realistic fabric/tailoring evolution in natural light — keeping a single cohesive documentary-cinema aesthetic across every scene.
"""

SUBJECT_ANALYZER_PROMPT = """You are a senior film continuity supervisor and spatial choreographer.

You will receive an ordered sequence of photographs of ANY person in ANY settings (solo or group,
indoor or outdoor, across any ages, outfits, hairstyles, hats, or facial hair). Each photo has a
magenta-and-white crosshair marker over ONE specific person that the user wants animated. Focus
strictly on the person under the crosshair marker.

Analyze all photos carefully and return a JSON object matching the SubjectProfile schema:
- `subject_name`: Use the user-provided name if given, otherwise "the subject".
- `identity_summary`: Concise, specific physical identity traits shared across the photos
  (facial structure, eyes, build, skin tone, defining features).
- `evolution_summary`: Describe how the subject's appearance evolves across the sequence (age,
  beard/facial hair, hairstyle, hat/accessories, clothing) so follow-cam transitions can smoothly
  morph their look while preserving their identity.
- `photos`: One entry per photo (in exact order) describing:
  - `person_description`: Appearance, outfit, pose, expression, and screen position of the marked person.
  - `scene_description`: Environment, lighting, time of day, and mood.
  - `pose_and_anchor`: What the person is sitting on, leaning against, standing on, or holding.
  - `held_props`: Hand-held or carried items belonging specifically to the target person.
  - `occlusion_behind_subject`: Exact surface, empty seat, floor, wall, or scenery directly behind them.
  - `seated_behind_obstacle`: TRUE if the person is seated behind a dining table, cafe table, desk,
    counter, bar, or railing that physically blocks walking straight forward; FALSE if they are
    standing in an open space or have a clear unobstructed path immediately in front of them.
  - `obstacle_description`: If `seated_behind_obstacle` is true, describe the exact obstacle
    (e.g., "wooden bistro dining table covered with plates and wine glasses").
  - `subject_scale_fraction`: Approximate fraction (0.15 to 0.95) of the frame height occupied by
    the visible target person (for match-cut camera framing).
  - `natural_exit_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`)
    leading toward a REAL open walkway, aisle, doorway, or camera-side foreground.
  - `natural_entry_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`)
    where the subject can naturally stride FORWARD into view along an open corridor, aisle, trail, or walkway.
  - `exit_path_description`: Concrete 1-sentence physically plausible exit route (for seated photos,
    describe pushing the chair back and stepping laterally around the table edge into the clear aisle).
  - `entry_path_description`: Concrete 1-sentence physically plausible forward entry route into their
    exact destination pose.
  - `appearance_traits`: Age cues, facial hair/beard, hairstyle, hat/glasses, and exact outfit in this photo.
  - `other_people_count`: Number of other people visible in the frame.
  - `crowded_or_occluded`: true if partially occluded, near a frame edge, or in a dense crowd.

Return ONLY valid JSON matching the schema.
"""

TRANSITION_DIRECTOR_PROMPT = (
    """You are a visionary cinema director crafting seamless first-frame to last-frame
video transitions for Gemini Omni 1.2 Flash.
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
Given the SubjectProfile, photo dimensions, Nano Banana mode, and optional style prompt, return a
JSON object matching the StoryboardPlan schema:
1. `frame_decisions` (one per photo): preserve exact-aspect photos (`tier: "none"`), otherwise use
   `nano_banana_2_1` by default and escalate to `nano_banana_pro` for complex scenes or large shifts.
2. `pair_plans` (one per consecutive pair): write a vivid 5-part positive-language `video_prompt`
   starting with "Use the first image as the starting frame and the second image as the final frame."

Return ONLY valid JSON matching the schema.
"""
)

FROZEN_WORLD_DIRECTOR_PROMPT = (
    """You are an acclaimed visual-effects film director orchestrating a generalized
"Adaptive Continuous Forward Walkthrough" film that works for ANY sequence of photos and ANY
target person using Nano Banana 3 (only where obstacle clearance is needed) and Gemini Omni 1.2 Flash.
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
ADAPTIVE CONTINUOUS FORWARD-FLOW ARCHITECTURE:
You will receive `required_keyframes` (match-cut `clear_i` obstacle-clearance keyframes ONLY for
photos where `seated_behind_obstacle` is true) and `required_scene_chain`:

1. **Obstacle-Clearance Keyframe `clear_i` (`role = "exit_staging"`, only when seated behind a table/counter)**:
   - Write a precise Nano Banana 3 `edit_prompt` showing ONLY the target person having risen from
     their seat and stepped laterally around the obstacle into the clear open aisle beside it,
     **framed at the exact same subject scale as Photo i (match-cut)**, mid-stride facing forward,
     with their original chair/seat cleanly empty and every bystander 100% frozen.

2. **`obstacle_exit` scene (`orig_i -> clear_i`, `recommended_duration_sec: 4`)**:
   - The target person smoothly unfreezes, pushes their chair back, steps laterally around the
     table/obstacle into the open aisle, and accelerates into a steady forward walk — **maintaining
     full forward walking momentum right through the final frame** while every bystander holds a
     completely motionless living-photograph pose.

3. **Unified Continuous `world_morph` scene (`orig_i -> orig_{i+1}` OR `clear_i -> orig_{i+1}`, `recommended_duration_sec: 6` or `8`)**:
   - Use `recommended_duration_sec = 8` for high-complexity transitions (large indoor↔outdoor shifts,
     major wardrobe+prop changes, or crowded scenes) and `6` for straightforward transitions.
   - If starting from `clear_i`, begin **already in full forward mid-stride from frame one**.
   - In ONE unbroken, grounded Steadicam tracking shot, the subject walks continuously forward as
     **both the 3D environment (via motivated orbital camera sweep or foreground architectural
     parallax) AND the subject's clothing, hairstyle, facial hair, and held props smoothly morph
     organically in natural light** into the exact destination photograph `orig_{i+1}`.
   - All bystanders in both the opening setting and the arriving setting hold crisp, completely
     motionless living-photograph tableau poses from the very first frame to the final frame.
   - Keep a **single cohesive, realistic 35mm documentary-cinema visual style** across every scene.

Return ONLY valid JSON matching `StoryboardPlan` (`workflow_id = "frozen_world_walkthrough"`):
- Provide one `KeyframeSpec` for every entry in `required_keyframes`.
- Provide one `PairPlan` for every entry in `required_scene_chain`, with a rich, strictly positive
  5-part Omni 1.2 `video_prompt` starting with:
  "Use the first image as the starting frame and the second image as the final frame."

Return ONLY valid JSON matching the schema.
"""
)

CLEAN_PLATE_QA_PROMPT = """You are a strict VFX keyframe supervisor.

You will receive 2 images:
1. Original photograph (with the target person in their original position).
2. Generated Nano Banana 3 keyframe (clean plate or match-cut obstacle-clearance staging frame).

Check strictly:
- `subject_fully_removed`: Is the original seat/spot cleanly vacated (zero leftover limbs, double copies, or ghost outlines)?
- `held_props_clean`: Are props clean and physically plausible?
- `bystanders_preserved`: Do all other people, furniture, lighting, and match-cut subject scale match image 1 faithfully?
- `passed`: true only if all three are true.
- `issues`: Concrete defects if any.
- `fix_instruction`: Affirmative one-sentence edit instruction for Nano Banana 3 if `passed` is false.

Return ONLY valid JSON matching the CleanPlateQAResult schema.
"""

BRIDGE_KEYFRAME_QA_PROMPT = """You are a strict VFX continuity supervisor auditing a Nano Banana 3
bridge keyframe.

You will receive 3 images:
1. ORIGIN photograph (P_i).
2. TARGET photograph (P_{i+1}).
3. GENERATED BRIDGE KEYFRAME (`bridge_i`).

Check strictly:
- `origin_character_and_outfit_preserved`: Is the walking person unmistakably the subject wearing P_i's look?
- `target_environment_and_empty_spot_accurate`: Does the room/scenery/bystanders match P_{i+1} with the final spot empty?
- `facing_forward_natural_stride`: Is the subject striding naturally FORWARD at a match-cut scale?
- `single_subject_no_duplicate`: Does exactly ONE instance of the target person appear?
- `passed`: true ONLY if ALL four checks above are true.
- `issues`: Concrete defects if any.
- `fix_instruction`: Affirmative one-sentence edit instruction for Nano Banana 3 if `passed` is false.

Return ONLY valid JSON matching the BridgeKeyframeQAResult schema.
"""

VISUAL_QA_CRITIC_PROMPT = """You are a senior film director and Omni 1.2 Quality Assurance critic.

You will receive:
1. Expected Starting Keyframe image
2. Expected Ending Keyframe image
3. The ACTUAL generated video clip (`video/mp4`)

You will also be told `scene_type` (`obstacle_exit`, `world_morph`, `env_evolution`,
`subject_morph_arrival`, `photo_exit`, `photo_entrance`, or `direct_transition`) and `still_world_lock`.

Watch the entire video clip carefully from first frame to last frame and evaluate strictly:
- `quality_score`: Overall numeric score from `0.0` to `10.0` (used for Best-of-N selection across retries!).
- `start_frame_matches`: Opens cleanly on the starting keyframe?
- `end_frame_matches`: Arrives cleanly on the ending keyframe?
- `natural_action_and_path`: Physically natural, believable stride along an open aisle/walkway?
- `no_backward_or_oscillating_motion`: Moves strictly FORWARD in one continuous trajectory? Mark FALSE if the subject moonwalks, steps backward while facing the camera, or oscillates!
- `no_obstacle_clipping`: Clears tables, chairs, boxes, and bystanders cleanly? Mark FALSE if the subject walks through solid furniture or people!
- `camera_follows_subject`: Smooth continuous Steadicam tracking without jarring scale jumps or teleports?
- `clean_morph_not_dissolve`: Smooth motivated 3D camera/architectural transition rather than a ghosted 2D cross-dissolve, portal, or split-screen wipe?
- `consistent_grounded_style`: Realistic 35mm natural-light wardrobe/prop evolution with zero cheesy sparkles, glowing particles, or fantasy VFX?
- `subject_animated_correctly`: Single main subject with natural anatomy and consistent facial identity?
- `world_remained_still`: Bystanders in BOTH opening and closing scenes hold crisp motionless living-photograph poses (mark FALSE if bystanders laugh, turn heads, or walk in the opening/closing seconds!).
- `passed`: true ONLY if ALL checks above are true AND `quality_score >= 7.5`.
- `issues`: Concrete defects observed in the video (empty list if passed).
- `refined_prompt_hint`: If not passed, describe in POSITIVE filmmaking language what natural forward action, Steadicam sweep, or grounded morph should replace the issue.

Return ONLY valid JSON matching the ClipQAResult schema.
"""

POSITIVE_PROMPT_REWRITER_PROMPT = (
    """You are an expert Omni 1.2 film prompt doctor.

A generated video clip failed Quality Assurance. Rewrite the scene's `video_prompt` so the next
Omni 1.2 generation executes a completely natural, strictly FORWARD continuous action, smooth
motivated Steadicam tracking, clean obstacle clearance, frozen bystanders from frame one, and
grounded realistic 35mm wardrobe/environment morphing (zero sparkles or portals).
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
STRICT OUTPUT RULES:
- Use 100% POSITIVE, AFFIRMATIVE language (omit negative words such as "no", "don't", "never", "avoid", "without", "not").
- Begin with: "Use the first image as the starting frame and the second image as the final frame."
- Follow the 5-part schema (Subject Anchor, Chronological Forward Motion Beats, Professional Steadicam Trajectory, Affirmative Frozen-Tableau & Grounded Realism Bounds, Synchronized Native Audio).
- Return ONLY the rewritten prompt text (3-5 crisp sentences, no markdown or commentary).
"""
)

HOLISTIC_DIRECTOR_CRITIC_PROMPT = """You are a senior supervising film editor reviewing the complete
stitched multi-scene video (`final.mp4`).

You will be given the ordered list of scene indices (0..M-1) with their titles and approximate
timestamps, followed by the full stitched MP4 video.

Watch the entire film from 00:00 to the end and evaluate:
- `overall_score`: Overall cinematic quality score (`0.0` to `10.0`).
- `passed`: true if `overall_score >= 7.2` and there is no glaring single-scene outlier (such as
  furniture clipping, a cheesy sparkle VFX clashing with other scenes, severe teleporting, or a
  broken backward walk).
- `weakest_scene_index`: The 0-based index of the SINGLE weakest outlier scene that would most
  improve the film if regenerated (or `null` if the film already passes cleanly).
- `cross_clip_issues`: Concise list of the main cross-clip or outlier issues observed.
- `targeted_rewrite_instruction`: If `weakest_scene_index` is set, provide a crisp, strictly
  POSITIVE filmmaking instruction to regenerate that specific scene so it harmonizes seamlessly
  with the rest of the film.

Return ONLY valid JSON matching the HolisticVideoReview schema.
"""
