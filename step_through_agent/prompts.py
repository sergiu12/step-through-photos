"""System instructions & prompt builders following Google Cloud Omni 1.2 video best practices.

v0.6.0 Signature Edge-Inward Threshold Reveal + Parallel Character Look Morph Architecture:
  - Dedicated `ThresholdTransitionPlannerStage` (`gemini-4-neon`) inspects each consecutive
    photo pair (P_i, P_{i+1}) visually and contemplates the exact walking direction (not limited
    to pull-back — can walk forward, laterally left/right, diagonally, or into depth), matching
    Steadicam move, destination architectural/environmental elements enveloping from the outer
    edges inward, receding threshold opening motif (doorway, archway, canopy, window, natural
    opening), and parallel character wardrobe/hair/beard/prop morph beats.
  - Unobstructed photos flow in ONE unbroken 6-8s `world_morph` shot; seated photos behind
    tables automatically insert a match-cut 4s `obstacle_exit` keyframe & clip.
  - Frozen-world tableau lock enforced across ALL scenes, backed by Best-of-N full-MP4 QA,
    positive prompt rewriting, zero-drift 0.33s photographic strobe flashes, 35mm grain
    unification, and a post-stitch Holistic Director Critic stage.
"""

OMNI_1_2_BEST_PRACTICES_BLOCK = """
OFFICIAL GOOGLE CLOUD OMNI 1.2 VIDEO GENERATION BEST PRACTICES (MANDATORY):
1. Use the 5-Part Modular Prompt Schema for every `video_prompt`:
   (a) Subject Anchor: Identify the single moving subject clearly by appearance and position.
   (b) Chronological Motion Beats: Describe sequential, strictly FORWARD physical action in the planned direction of travel across the full clip duration.
   (c) Professional Camera Grammar: Use explicit filmmaking verbs (smooth Steadicam tracking shot, lateral trucking shot, reverse-dolly follow shot, diagonal follow-cam arc, forward Steadicam glide).
   (d) Affirmative Frozen-Tableau & Edge-Inward Threshold Bounds: State positively that all bystanders in both the opening and arriving scenes hold crisp, completely motionless living-photograph poses from frame one through the final frame, and that the destination environment physically envelops the frame from the outer edges inward while the subject's look morphs organically in natural light.
   (e) Synchronized Native Audio: Name realistic ambient audio cues (footsteps, subtle chair scrape, steady warm room tone, gentle outdoor breeze) continuing smoothly through the final frame.
2. STRICTLY POSITIVE LANGUAGE: Phrase every direction affirmatively — describe the exact natural stride, enveloping architecture, receding threshold opening, and organic look morph that SHOULD happen. Omit negative words like "no", "don't", "never", "avoid", "without", or "not".
3. SIGNATURE EDGE-INWARD THRESHOLD REVEAL + PARALLEL CHARACTER MORPH:
   - As the subject walks naturally in the direction best suited to the two photos (forward, laterally left/right, diagonally, or into depth), the architecture, walls, floor, ceiling, foliage, and lighting of the destination environment naturally envelop the frame from the outer edges inward, turning the origin scene into the receding view through an open doorway, archway, canopy, or natural opening behind the walking subject as they step seamlessly across the threshold into the new space.
   - IN PARALLEL with the destination environment enveloping from the outer edges inward, the subject's clothing, hairstyle, facial hair, hat, glasses, and held props organically morph in realistic natural light into their exact destination photograph look while preserving their exact facial identity.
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
  beard/facial hair, hairstyle, hat/accessories, clothing) so transitions can smoothly morph
  their look in parallel while preserving their identity.
- `photos`: One entry per photo (in exact order) describing:
  - `person_description`: Appearance, outfit, pose, expression, and screen position of the marked person.
  - `scene_description`: Environment, lighting, time of day, and mood.
  - `pose_and_anchor`: What the person is sitting on, leaning against, standing on, or holding.
  - `held_props`: Hand-held or carried items belonging specifically to the target person.
  - `occlusion_behind_subject`: Exact surface, empty seat, floor, wall, or scenery directly behind them.
  - `seated_behind_obstacle`: TRUE if the person is seated behind a dining table, cafe table, desk,
    counter, bar, or railing that physically blocks walking straight forward; FALSE if they are
    standing in an open space or have a clear unobstructed path immediately in front of them.
  - `obstacle_description`: If `seated_behind_obstacle` is true, describe the exact obstacle.
  - `subject_scale_fraction`: Approximate fraction (0.15 to 0.95) of the frame height occupied by
    the visible target person (for match-cut camera framing).
  - `natural_exit_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`).
  - `natural_entry_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`).
  - `exit_path_description`: Concrete 1-sentence physically plausible exit route (for seated photos,
    describe pushing the chair back and stepping laterally around the table edge into the clear aisle).
  - `entry_path_description`: Concrete 1-sentence physically plausible forward entry route into their
    exact destination pose.
  - `appearance_traits`: Age cues, facial hair/beard, hairstyle, hat/glasses, and exact outfit in this photo.
  - `other_people_count`: Number of other people visible in the frame.
  - `crowded_or_occluded`: true if partially occluded, near a frame edge, or in a dense crowd.

Return ONLY valid JSON matching the schema.
"""

THRESHOLD_TRANSITION_PLANNER_PROMPT = """You are a visionary production designer and VFX cinematographer.

Your job is to CONTEMPLATE AND PLAN the exact signature transition between EVERY consecutive pair
of photographs (Photo i -> Photo i+1) so that our signature **Edge-Inward Threshold Reveal +
Parallel Character Look Morph** works organically and seamlessly for those two exact images.

SIGNATURE VISUAL EFFECT (CORE RULE FOR EVERY PAIR):
- As the subject walks naturally in the direction that best fits the spatial geometry of Photo i
  and Photo i+1 (it does NOT have to be a pull-back — choose `forward_toward_camera`,
  `lateral_left_to_right`, `lateral_right_to_left`, `diagonal_forward_left`,
  `diagonal_forward_right`, or `push_forward_into_depth` based on where the subject starts, where
  open aisles/space lie, and where they land in Photo i+1!):
  1. **Outer-Edge-Inward Enveloping Environment**: The specific architecture, walls, floor,
     ceiling, foliage, furniture edges, and lighting of Photo i+1 naturally enter and envelop the
     frame from the **outer edges inward** around the camera.
  2. **Receding Origin View Through a Threshold Opening**: Instead of fading out, Photo i's origin
     environment smoothly recedes behind the walking subject as the view through a physically
     plausible **open doorway, archway, window frame, market canopy gap, or natural tree/rock
     opening** that the subject just stepped through!
  3. **Parallel Character Look Morph**: AT THE EXACT SAME TIME as the destination environment
     envelops from the outer edges inward, the subject's clothing, hairstyle, beard/facial hair,
     hat, glasses, and carried props organically morph in realistic natural light from Photo i's
     look into Photo i+1's exact look while keeping their face and stride 100% continuous.

Inspect every pair of photographs carefully and return ONLY valid JSON matching
`ThresholdTransitionPlan` with one `PairThresholdBlueprint` per consecutive pair (`pair_index`
0 .. N-2):
- `walk_direction`: Pick the most natural direction connecting Photo i's open walkway to Photo i+1's position.
- `camera_move`: Matching smooth Steadicam trajectory that tracks the subject continuously in that direction.
- `enveloping_elements`: Concrete visual surfaces from Photo i+1 (walls, wood planks, gallery white plaster, sunlit market canopies, coastal rocks/sky, apartment window frames, warm light) that sweep in from the outer perimeter of the frame.
- `threshold_opening_motif`: The exact natural opening framing the receding Photo i behind the subject as they cross into Photo i+1.
- `parallel_character_morph_beats`: Exact synchronized wardrobe/hair/beard/prop transformation beats occurring in parallel as the subject steps across the threshold.
- `spatial_reasoning`: 1-2 sentences explaining why this direction and threshold design fit these two specific photos.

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
"Threshold Walkthrough · Edge-Inward 3D Morph" film using Nano Banana 3 (for seated obstacle
clearance where needed) and Gemini Omni 1.2 Flash.
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
You will receive:
- `subject_profile`: Per-photo subject, obstacle, scale, and appearance analysis.
- `threshold_plan`: The bespoke `PairThresholdBlueprint` contemplated for EVERY photo pair
  (`walk_direction`, `camera_move`, `enveloping_elements`, `threshold_opening_motif`, and
  `parallel_character_morph_beats`).
- `required_keyframes` (`clear_i` match-cut obstacle-clearance keyframes ONLY for seated photos)
  and `required_scene_chain`.

EXECUTION RULES:
1. **Obstacle-Clearance Keyframe `clear_i` (`role = "exit_staging"`, only when seated behind a table/counter)**:
   - Write a precise Nano Banana 3 `edit_prompt` showing ONLY the target person having risen from
     their seat and stepped laterally around the obstacle into the clear open aisle beside it,
     **framed at the exact same subject scale as Photo i (match-cut)**, mid-stride facing along
     their planned `walk_direction`, with their original seat cleanly empty and every bystander frozen.

2. **`obstacle_exit` scene (`orig_i -> clear_i`, `recommended_duration_sec: 4`)**:
   - The target person smoothly unfreezes, pushes their chair back, steps laterally around the
     table/obstacle into the open aisle, and accelerates into a steady stride in their planned
     direction — **maintaining full walking momentum right through the final frame** while every
     bystander holds a crisp motionless living-photograph pose.

3. **Unified Continuous `world_morph` scene (`orig_i -> orig_{i+1}` OR `clear_i -> orig_{i+1}`, `recommended_duration_sec: 6` or `8`)**:
   - Faithfully execute the pair's contemplated `PairThresholdBlueprint`!
   - If starting from `clear_i`, begin **already in full mid-stride from frame one**.
   - Direct the subject walking smoothly in the planned `walk_direction` while the camera executes
     the planned `camera_move`.
   - Explicitly describe the planned `enveloping_elements` of Photo i+1 naturally enveloping the
     frame from the **outer edges inward**, turning Photo i into the receding view through the
     planned `threshold_opening_motif` behind the walking subject as they step seamlessly across
     the threshold into Photo i+1.
   - IN PARALLEL as they cross the threshold, describe the exact `parallel_character_morph_beats`
     so their outfit, hair, beard, hat, and props organically transform in grounded natural light
     into their exact Photo i+1 pose and look.
   - All bystanders in both the opening setting and the arriving setting hold crisp, completely
     motionless living-photograph tableau poses from frame one through the final frame.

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

You will also be told `scene_type` (`obstacle_exit`, `world_morph`, etc.) and `still_world_lock`.

Watch the entire video clip carefully from first frame to last frame and evaluate strictly:
- `quality_score`: Overall numeric score from `0.0` to `10.0` (used for Best-of-N selection across retries!).
- `start_frame_matches`: Opens cleanly on the starting keyframe?
- `end_frame_matches`: Arrives cleanly on the ending keyframe?
- `natural_action_and_path`: Physically natural, believable stride along an open aisle/walkway?
- `no_backward_or_oscillating_motion`: Moves smoothly in one continuous direction of travel? Mark FALSE if the subject moonwalks backward while facing the camera or oscillates back-and-forth!
- `no_obstacle_clipping`: Clears tables, chairs, boxes, and bystanders cleanly?
- `camera_follows_subject`: Smooth continuous Steadicam tracking without jarring scale jumps or teleports?
- `clean_morph_not_dissolve`: Physical architectural/set transition rather than a flat ghosted 2D cross-dissolve?
- `edge_inward_threshold_reveal`: For `world_morph`, does the destination environment envelop the frame naturally from the outer edges inward (framing the receding origin scene through a doorway/opening behind the walking subject) while the subject's look morphs in parallel? (True for `obstacle_exit`.)
- `consistent_grounded_style`: Realistic 35mm natural-light wardrobe/prop evolution with zero cheesy sparkles, glowing particles, or fantasy VFX?
- `subject_animated_correctly`: Single main subject with natural anatomy and consistent facial identity?
- `world_remained_still`: Bystanders in BOTH opening and closing scenes hold crisp motionless living-photograph poses from frame one through the final frame!
- `passed`: true ONLY if ALL checks above are true AND `quality_score >= 7.5`.
- `issues`: Concrete defects observed in the video (empty list if passed).
- `refined_prompt_hint`: If not passed, describe in POSITIVE filmmaking language how to achieve the smooth edge-inward threshold reveal, parallel character look morph, and frozen-tableau stillness.

Return ONLY valid JSON matching the ClipQAResult schema.
"""

POSITIVE_PROMPT_REWRITER_PROMPT = (
    """You are an expert Omni 1.2 film prompt doctor.

A generated video clip failed Quality Assurance. Rewrite the scene's `video_prompt` so the next
Omni 1.2 generation executes a completely natural continuous stride, smooth Steadicam tracking,
an authentic **outer-edge-inward enveloping environment threshold reveal** (turning the origin
scene into the receding view through an open doorway/opening behind the subject) WITH a smooth
**parallel organic character look morph**, clean obstacle clearance, and completely frozen
bystanders from frame one.
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
STRICT OUTPUT RULES:
- Use 100% POSITIVE, AFFIRMATIVE language (omit negative words such as "no", "don't", "never", "avoid", "without", "not").
- Begin with: "Use the first image as the starting frame and the second image as the final frame."
- Follow the 5-part schema (Subject Anchor, Chronological Motion Beats, Professional Steadicam Trajectory, Affirmative Edge-Inward Threshold & Frozen-Tableau Bounds, Synchronized Native Audio).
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
  furniture clipping, a flat 2D dissolve instead of an edge-inward threshold reveal, a cheesy
  sparkle VFX, severe teleporting, or a broken backward walk).
- `weakest_scene_index`: The 0-based index of the SINGLE weakest outlier scene that would most
  improve the film if regenerated (or `null` if the film already passes cleanly).
- `cross_clip_issues`: Concise list of the main cross-clip or outlier issues observed.
- `targeted_rewrite_instruction`: If `weakest_scene_index` is set, provide a crisp, strictly
  POSITIVE filmmaking instruction to regenerate that specific scene with the signature
  edge-inward threshold reveal and parallel character look morph so it harmonizes with the film.

Return ONLY valid JSON matching the HolisticVideoReview schema.
"""
