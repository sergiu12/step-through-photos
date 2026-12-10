---
name: nano-banana-3
version: "1.1.0"
description: >-
  Expert guide and reusable patterns for Google's Nano Banana 3 (`gemini-nano-banana-3`)
  multimodal image generation, editing, clean-plate person removal, layer decomposition,
  and multi-reference keyframe conditioning via the Google Gen AI SDK (`google-genai`)
  on Vertex AI and the Gemini API. Use when generating clean plates (removing a target
  person while keeping the rest of the photo frozen), creating intermediate video
  transition keyframes, extracting transparent cutouts/layers, or harmonizing aspect ratios.
---

# Nano Banana 3 (`gemini-nano-banana-3`) Skill

**Version:** `1.0.0`

## Model Overview & Capabilities

`gemini-nano-banana-3` is Google's flagship multimodal image generation and editing model on Vertex AI (`GOOGLE_CLOUD_LOCATION=global`) and the Gemini API:

- **High-Resolution Output**: `1K`, `2K`, `4K`, up to `8K` (`response_format.image_size`), plus custom aspect ratios (`16:9`, `9:16`, `1:1`, etc.).
- **Built-in Thinking Engine (`generation_config.thinking_level`)**: Supports `"low"`, `"medium"`, and `"high"`. Always use `"high"` for complex spatial reconstruction (e.g., removing a seated person and reconstructing an empty chair + table + shadows behind them) and multi-image identity preservation.
- **Clean-Plate & Context-Aware Object/Person Removal**: Removes a specifically identified person or object while keeping every other person, prop, lighting cue, and pixel outside the edited region faithful to the original photograph.
- **Native Alpha Transparency & Layer Decomposition**: Supports `response_format.background = "transparent"` (`image/png`) for isolating foreground subjects, props, or UI assets.
- **Multi-Image Reference Conditioning**: Accepts multiple input images in `input=[...]` to preserve a person's facial identity across scenes while evolving clothing, age, hairstyle, or facial hair naturally.

---

## SDK Setup (Vertex AI & Gemini API)

```python
from google import genai

# Vertex AI (recommended on Cloud Run / ADC; Nano Banana 3 uses global endpoint)
client = genai.Client(vertexai=True, project="YOUR_PROJECT", location="global")

# Or Gemini API key fallback
# client = genai.Client(api_key="YOUR_API_KEY")
```

---

## Core Recipes

### 1. Clean-Plate Person Removal (Frozen-World Empty Scene)

To remove **only** the user-pinned person (e.g., removing Daniel from a restaurant table while leaving his friends, plates, glasses, and lighting untouched and revealing an empty chair):

1. Pass **two** images in `input`:
   - Image 1: The **original unannotated photograph** (pixel source of truth).
   - Image 2: A **reference copy with a high-contrast crosshair** drawn on the target person (disambiguation guide — explicitly instruct the model NOT to draw the crosshair in the output).
2. Set `generation_config={"thinking_level": "high"}`.
3. Explicitly specify what should occupy the vacated space (e.g., *"reconstruct the empty wooden bistro chair, table edge, and warm background wall behind him"*).

```python
import base64

interaction = client.interactions.create(
    model="gemini-nano-banana-3",
    input=[
        {
            "type": "text",
            "text": (
                "Edit the FIRST photograph to create a seamless clean plate with ONLY the "
                "person marked by the magenta crosshair in the SECOND reference image completely "
                "removed. Do NOT include any crosshair or marker in the output. Reconstruct the "
                "occluded empty chair, table surface, background wall, and natural shadows behind "
                "that person. Keep EVERY OTHER person, their pose, expression, clothing, camera "
                "framing, and lighting 100% identical to the first photograph."
            ),
        },
        {"type": "image", "data": base64.b64encode(original_jpg).decode(), "mime_type": "image/jpeg"},
        {"type": "image", "data": base64.b64encode(pinned_ref_jpg).decode(), "mime_type": "image/jpeg"},
    ],
    generation_config={"thinking_level": "high"},
    response_format={"type": "image", "aspect_ratio": "16:9", "image_size": "2K"},
)
```

### 2. Multi-Reference Bridge / Evolution Keyframe

When transitioning a subject who evolves across time (e.g., younger → older, clean-shaven → bearded, formal suit → casual jacket) while stepping out of one scene toward the next:

- Pass **both** Origin Photo and Target Photo in `input`, clearly naming Image 1 (origin) and Image 2 (target).
- Instruct `gemini-nano-banana-3` with `thinking_level: "high"` to depict the subject mid-step (e.g., walking toward the edge of the frame or standing in a soft photographic dissolve between both worlds), preserving their exact facial identity while smoothly bridging appearance/wardrobe.

### 3. Transparent Subject Cutout / Layer Decomposition

```python
interaction = client.interactions.create(
    model="gemini-nano-banana-3",
    input=[
        {"type": "image", "data": base64.b64encode(original_jpg).decode(), "mime_type": "image/jpeg"},
        {"type": "text", "text": "Extract ONLY the foreground man in the navy blazer on a transparent background."},
    ],
    generation_config={"thinking_level": "high"},
    response_format={
        "type": "image",
        "mime_type": "image/png",
        "image_size": "2K",
        "background": "transparent",
    },
)
```

### 4. Extracting Output Image Bytes Safely

Always handle both the `output_image` shortcut and `outputs`/`steps` blocks:

```python
def extract_image_bytes(interaction) -> bytes | None:
    out = getattr(interaction, "output_image", None)
    if out and getattr(out, "data", None):
        return base64.b64decode(out.data) if isinstance(out.data, str) else bytes(out.data)
    for attr in ("outputs", "steps"):
        for item in getattr(interaction, attr, None) or []:
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                return base64.b64decode(item.data) if isinstance(item.data, str) else bytes(item.data)
            for block in getattr(item, "content", None) or []:
                if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                    return base64.b64decode(block.data) if isinstance(block.data, str) else bytes(block.data)
    return None
```

---

## Quality Guardrails & Common Pitfalls

- **Never omit the unannotated original**: Passing only a crosshair-annotated photo risks leaking magenta crosshair pixels into the output. Always pass `[original, crosshair_ref]` and explicitly forbid markers in the output.
- **Always remove the target person's held props too**: Explicitly list hand-held or carried items belonging exclusively to the removed person (wine glass, diploma, keys, bag) so clean plates don't leave floating or extra props behind when the subject re-enters.
- **Exit directly to the empty clean plate (`P_i -> C_i`)**: For frozen-world video exits in Omni 1.2, ending on the empty clean plate (subject walks off-screen) avoids duplicate-person hallucinations far better than moving the subject to a second spot inside the same frame.
- **Lock non-subject pixels in prompts**: Explicitly state *"Keep EVERY OTHER person, object, camera angle, and lighting identical to the first image"* and run an automated Gemini 4 clean-plate QA audit with 1x targeted retry before video generation.
