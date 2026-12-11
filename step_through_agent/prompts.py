"""System instructions & prompt builders following Google Cloud Omni 1.2 video best practices.

v0.4.0 Two-Phase Decoupled Forward Flow Architecture:
  For every consecutive photo pair (P_i -> P_{i+1}), we decouple Environment Evolution from
  Character Look Evolution via ONE Nano Banana 3 Bridge Keyframe `bridge_i` (`origin_in_target_env`):
    - `bridge_i` places the ORIGIN subject S_i (wearing Photo i's exact outfit/look) striding
      naturally FORWARD into the TARGET environment E_{i+1} (with S_{i+1}'s destination spot
      cleanly empty and bystanders frozen).
    - Phase 1 (`env_evolution`: P_i -> bridge_i): S_i keeps their exact origin look and moves
      continuously FORWARD along an unobstructed path while a smooth Steadicam tracks them and
      the 3D environment physically evolves from E_i into E_{i+1}.
    - Phase 2 (`subject_morph_arrival`: bridge_i -> P_{i+1}): Target environment E_{i+1} stays
      locked and frozen while S_i continues their unbroken FORWARD stride to their destination
      spot, smoothly morphing their outfit, hair, beard, hat, and props into S_{i+1}'s exact look.
"""

OMNI_1_2_BEST_PRACTICES_BLOCK = """
OFFICIAL GOOGLE CLOUD OMNI 1.2 VIDEO GENERATION BEST PRACTICES (MANDATORY):
1. Use the 5-Part Modular Prompt Schema for every `video_prompt`:
   (a) Subject Anchor: Identify the single moving subject clearly by appearance and position.
   (b) Chronological Motion Beats: Describe sequential, strictly FORWARD physical action across the full clip duration (e.g., "In the first half..., in the second half...").
   (c) Professional Camera Grammar: Use explicit filmmaking verbs (smooth Steadicam tracking shot, steady forward follow-cam glide, gentle lateral trucking shot, graceful orbital dolly-in).
   (d) Affirmative Spatial & Tableau Bounds: Describe what remains poised and still positively ("All surrounding people hold a crisp, motionless living-photograph tableau pose with steady gaze and fixed hands, while architectural lines stay solid").
   (e) Synchronized Native Audio: Name realistic ambient audio cues (footsteps, chair scrape, warm room tone, gentle breeze, soft crowd hush).
2. STRICTLY POSITIVE LANGUAGE: Phrase every direction affirmatively — describe the exact natural forward stride, clear walkway, and smooth 3D morph that SHOULD happen. Omit negative words like "no", "don't", "never", "avoid", or "without".
3. STRICTLY FORWARD CONTINUOUS MOMENTUM: Every step, turn, and camera move progresses smoothly FORWARD toward the destination — the subject always turns naturally in their direction of travel and walks forward with unbroken forward momentum.
4. PHYSICAL MORPHING OVER DISSOLVES: Describe continuous 3D physical morphing (solid walls, floors, furniture, foliage, light, and fabric reshaping smoothly around the striding subject in one unbroken tracking shot).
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
  - `natural_exit_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`)
    leading toward a REAL open walkway, aisle, doorway, or camera-side foreground.
  - `natural_entry_direction`: Best unobstructed architectural direction (`left`, `right`, `back`, `foreground`)
    where the subject can naturally stride FORWARD into view along an open corridor, aisle, trail, or walkway.
  - `exit_path_description`: Concrete 1-sentence physically plausible forward exit route (e.g., "Rise
    smoothly from the wooden cafe chair, turn naturally into the wide central wooden aisle, and
    stride forward toward the sunlit front").
  - `entry_path_description`: Concrete 1-sentence physically plausible forward entry route (e.g., "Stride
    forward along the wide white gallery aisle from the open doorway on the left directly toward the
    center-right spot").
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
   Keep the camera continuously tracking the main subject as the surrounding environment and the
   subject's outfit/beard/hair/accessories smoothly morph in 3D space from the first photo into the
   exact pose and setting of the second photo.

Return ONLY valid JSON matching the schema.
"""
)

FROZEN_WORLD_DIRECTOR_PROMPT = (
    """You are an acclaimed visual-effects film director orchestrating a generalized
"Two-Phase Continuous Forward Walkthrough" film that works for ANY sequence of photos and ANY
target person using Nano Banana 3 (origin-in-target bridge keyframes) and Gemini Omni 1.2 Flash.
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
TWO-PHASE DECOUPLED FORWARD-FLOW ARCHITECTURE (ELIMINATES BACK-AND-FORTH & DISSOLVES):
For every consecutive photo pair (Photo i -> Photo i+1), you plan ONE bridge keyframe and TWO
unhurried continuous forward scenes:

1. **Bridge Keyframe `bridge_i` (`role = "origin_in_target_env"`)**:
   - Places the **ORIGIN subject S_i** (wearing Photo i's EXACT clothing, hair, beard, hat, and
     appearance — completely unchanged from Photo i!) striding naturally **FORWARD** in mid-stride
     along Photo i+1's open `entry_path_description` inside the **TARGET environment E_{i+1}**.
   - The target person's final destination seat/spot in Photo i+1 is cleanly empty and ready for
     them, while every bystander from Photo i+1 holds their exact frozen photograph pose.
   - The subject's body and gaze face **FORWARD** toward their destination spot in E_{i+1}.

2. **Phase 1 — `env_evolution` (`orig_i -> bridge_i`, `still_world_lock: false`)**:
   - The subject S_i unfreezes from Photo i, turns smoothly in their direction of travel, and
     strides **continuously FORWARD** along a clear open walkway while a smooth Steadicam tracking
     shot follows them continuously.
   - Throughout Phase 1, S_i retains their **exact Photo i clothing and look** while the surrounding
     3D architecture, floor, lighting, and atmosphere physically evolve and reshape around them
     from Environment E_i into Environment E_{i+1}.

3. **Phase 2 — `subject_morph_arrival` (`bridge_i -> orig_{i+1}`, `still_world_lock: true`)**:
   - Environment E_{i+1} and all bystanders are already established and hold a crisp, motionless
     living-photograph tableau pose throughout the shot.
   - S_i carries their **same unbroken forward walking momentum** along the open aisle straight
     into their unoccupied destination seat/spot, as their clothing, hairstyle, beard, hat, and
     carried props **smoothly morph in 3D** from their Photo i look into their exact Photo i+1 look,
     settling gracefully into the exact pose and expression of Photo i+1.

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
2. Generated Nano Banana 3 clean-plate keyframe.

Check strictly:
- `subject_fully_removed`: Is the original spot vacated cleanly (zero leftover limbs, double copies, or ghost outlines)?
- `held_props_clean`: Are props clean and physically plausible?
- `bystanders_preserved`: Do all other people, furniture, lighting, and camera framing match image 1 faithfully?
- `passed`: true only if all three are true.
- `issues`: Concrete defects if any.
- `fix_instruction`: Affirmative one-sentence edit instruction for Nano Banana 3 if `passed` is false.

Return ONLY valid JSON matching the CleanPlateQAResult schema.
"""

BRIDGE_KEYFRAME_QA_PROMPT = """You are a strict VFX continuity supervisor auditing a Nano Banana 3
"Origin Subject in Target Environment" bridge keyframe.

You will receive 3 images:
1. ORIGIN photograph (P_i) — defines the exact ORIGIN clothing, hair, beard, and look of the subject.
2. TARGET photograph (P_{i+1}) — defines the exact TARGET environment, lighting, bystanders, and destination spot.
3. GENERATED BRIDGE KEYFRAME (`bridge_i`) — should show the ORIGIN subject (wearing P_i's exact outfit/look)
   striding naturally FORWARD along an open walkway inside the TARGET environment (P_{i+1}), while the
   target destination seat/spot is cleanly empty and all bystanders from P_{i+1} remain frozen.

Check strictly:
- `origin_character_and_outfit_preserved`: Is the walking person unmistakably the subject wearing
  P_i's ORIGIN outfit/look (and NOT prematurely changed into P_{i+1}'s outfit)?
- `target_environment_and_empty_spot_accurate`: Does the room/scenery/bystanders match P_{i+1}
  faithfully with the subject's final P_{i+1} seat/spot cleanly unoccupied?
- `facing_forward_natural_stride`: Is the subject oriented naturally FORWARD walking toward their
  destination spot (in a natural forward stride, not facing away or awkwardly cramped)?
- `single_subject_no_duplicate`: Does exactly ONE instance of the target person appear in the frame?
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

You will also be told `scene_type` (`env_evolution`, `subject_morph_arrival`, `world_morph`,
`photo_exit`, `photo_entrance`, or `direct_transition`) and `still_world_lock` (`true` or `false`).

Watch the entire video clip carefully from first frame to last frame and evaluate strictly:
- `start_frame_matches`: Does the video open cleanly on the starting keyframe?
- `end_frame_matches`: Does the video arrive cleanly on the ending keyframe?
- `natural_action_and_path`: Is the subject's physical action natural and believable along an open
  walkway/aisle (never squeezing between seated people, teleporting, or duplicating)?
- `no_backward_or_oscillating_motion`: Does the subject move strictly FORWARD in a single continuous
  trajectory? Mark FALSE immediately if the subject moonwalks, steps backward while facing the camera,
  hesitates back-and-forth, or reverses direction!
- `camera_follows_subject`: Does the camera track the main subject smoothly and continuously without
  dead lock-offs or abrupt scale jumps?
- `clean_morph_not_dissolve`: For `env_evolution`, `world_morph`, or `direct_transition`, does the
  environment reshape smoothly in 3D space rather than fading through a ghosted 2D cross-dissolve or
  split-screen wipe? (True for `subject_morph_arrival`, `photo_exit`, `photo_entrance`.)
- `clean_phase_separation`:
  - For `env_evolution`: Does the subject keep their ORIGIN clothing/look while the 3D environment evolves?
  - For `subject_morph_arrival`: Does the TARGET environment remain stable/frozen while the subject
    glides forward and smoothly morphs into their TARGET clothing/look?
  - (True for other scene types.)
- `subject_animated_correctly`: Does the single main subject move with natural anatomy and identity?
- `world_remained_still`: When `still_world_lock` is true, do all bystanders hold a poised motionless
  tableau throughout the clip? (Always true if `still_world_lock` is false.)
- `passed`: true ONLY if ALL checks above are true.
- `issues`: Specific concrete defects observed in the video (empty list if passed).
- `refined_prompt_hint`: If not passed, describe in POSITIVE filmmaking language what natural forward
  action, Steadicam move, or 3D morph should replace the issue.

Return ONLY valid JSON matching the ClipQAResult schema.
"""

POSITIVE_PROMPT_REWRITER_PROMPT = (
    """You are an expert Omni 1.2 film prompt doctor.

A generated video clip failed Quality Assurance. Rewrite the scene's `video_prompt` so the next
Omni 1.2 generation executes a completely natural, strictly FORWARD continuous action, smooth
Steadicam follow-cam movement, and clean phase separation (either 3D environment evolution with
constant origin outfit, or frozen target environment with smooth character wardrobe/look morph).
"""
    + OMNI_1_2_BEST_PRACTICES_BLOCK
    + """
STRICT OUTPUT RULES:
- Use 100% POSITIVE, AFFIRMATIVE language (omit negative words such as "no", "don't", "never", "avoid", "without", "not").
- Begin with: "Use the first image as the starting frame and the second image as the final frame."
- Follow the 5-part schema (Subject Anchor, Chronological Forward Motion Beats, Professional Steadicam Trajectory, Affirmative Tableau/Morph Bounds, Synchronized Native Audio).
- Return ONLY the rewritten prompt text (3-5 crisp sentences, no markdown or commentary).
"""
)
