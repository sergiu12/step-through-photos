# Step Through Photos (v0.4.0)

Turn an ordered sequence of photos of a person into a single, seamless cinematic video. Upload photos, drag to order them, click directly on the person in each photo, and watch **Step Through Photos** animate that person moving naturally through each scene and transitioning into the next photo — generating every photo pair **in parallel** and stitching them into one continuous video.

> [!CAUTION]
> <sub><sub>**Disclaimer**</sub></sub>
>
> <sub><sub>This code is provided "as-is" as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.</sub></sub>
>
> <sub><sub>The views and opinions expressed in this repository are solely my own.</sub></sub>

## Architecture

**Step Through Photos** pairs a studio-grade React + Vite frontend with a FastAPI server and a hybrid **Google ADK** (`google-adk` / `agents-cli`) multi-agent pipeline deployed as a single container on **Google Cloud Run** (protected by **Identity-Aware Proxy (IAP)** and backed by **Google Cloud Storage**):

```mermaid
flowchart LR
    U["Web Studio UI\n(Upload · Order · Pin Person)"] --> S["FastAPI + ADK Server\n(Cloud Run + IAP)"]
    S --> A1["1. Subject Analyzer\n(Gemini 4 Neon)"]
    A1 --> A2["2. Transition Director\n(Gemini 4 Neon)"]
    A2 --> A3["3. Parallel Frame Prep\n(Nano Banana 2.1 / Pro)"]
    A3 --> A4["4. Parallel Clip Gen\n(Omni 1.2 Flash\nFirst & Last Frame)"]
    A4 --> A5["5. Visual QA Critic\n(Gemini 4 Neon)"]
    A5 --> A6["6. Seamless Stitcher\n(FFmpeg)"]
    A6 --> GCS["Storage\n(GCS / Local FS)"]
```

### Models Used

| Role | Default Model ID | Escalation / Notes |
| --- | --- | --- |
| Subject Vision Analysis & QA Critic | `gemini-4-neon` | Grounding `(x, y)` person pins, evolution tracking & verifying clip start/end/still-world fidelity |
| Transition & Story Director | `gemini-4-hydrogen` | Choreographs direct pair transitions or multi-scene frozen-world entry/exit stories |
| Frame Prep (Direct Pair Workflow) | `gemini-nano-banana-2.1` | Escalates to **Nano Banana Pro** (`gemini-3-pro-image`) for complex scenes or large aspect-ratio gaps |
| Clean Plates & Staging Keyframes (Frozen World Workflow) | `gemini-nano-banana-3` | Removes ONLY the target person (e.g., empty chair) & creates exit staging frames with `thinking_level="high"` |
| First-to-Last Frame Video Generation | `gemini-omni-1.2-flash` | Runs all scenes in parallel via the Gen AI Interactions API |

### Pluggable ADK Workflows

Workflows are registered in [`step_through_agent/workflows/registry.py`](step_through_agent/workflows/registry.py) and exposed automatically via `GET /api/workflows`:

1. **`frozen_world_walkthrough` (Continuous Walkthrough · Two-Phase 3D Morph — primary UI workflow)** — Decouples **Environment Evolution** from **Character Look Evolution** via audited **Nano Banana 3** bridge keyframes (`origin_in_target_env`) so the pinned subject flows strictly **forward** with zero back-and-forth motion. Phase 1 (`env_evolution`) moves the origin subject forward while the 3D environment evolves into the target setting; Phase 2 (`subject_morph_arrival`) continues their forward stride inside the frozen target environment as their outfit, hair, beard, and props morph into the target photo. Every scene is audited on full MP4 video by **Gemini 4 Neon** with automatic positive-language prompt rewriting, and stitched with zero A/V drift and a crisp photographic **camera flash + shutter click** on every real input photograph.
2. **`direct_pair_transition` (Legacy Backend Compatibility)** — Retained in the backend workflow registry for backward compatibility with existing API callers and saved projects (hidden from the Studio UI).

To add a custom workflow or swap agents, define a `WorkflowSpec` in `step_through_agent/workflows/` and call `register_workflow(...)`.

### Agent Skills

| Skill | Version | Path |
| --- | --- | --- |
| `nano-banana-3` | `1.1.0` | [`.agents/skills/nano-banana-3/SKILL.md`](.agents/skills/nano-banana-3/SKILL.md) |

## Project Structure

```text
step-through-photos/
├── step_through_agent/     # Standalone ADK agent package (compatible with `adk web` & `agents-cli`)
│   ├── agent.py            # Root SequentialAgent + dynamic parallel BaseAgents
│   ├── config.py           # Model IDs, concurrency & runtime settings
│   ├── schemas.py          # Pydantic schemas for projects, pins, pair plans & clips
│   ├── prompts.py          # Gemini 4 instructions
│   └── tools/              # Gen AI client, Nano Banana prep, Omni 1.2 video gen, FFmpeg stitcher, storage
├── backend/                # FastAPI server wrapping ADK + REST/SSE APIs + SPA static hosting
├── frontend/               # React + TypeScript + Vite + Tailwind CSS Studio UI
├── tests/                  # Unit, live Vertex AI pipeline QA, and Playwright E2E UI tests
├── Dockerfile              # Multi-stage container (Node frontend build + Python 3.12 + FFmpeg)
└── agents-cli-manifest.yaml
```

## Local Setup & Development

### Prerequisites
- Python `>=3.11,<3.14` and [`uv`](https://docs.astral.sh/uv/)
- Node.js `>=20` and `npm`
- `ffmpeg` and `ffprobe` on `PATH`
- Google Cloud ADC (`gcloud auth application-default login`) or a `GEMINI_API_KEY`

### Quick Start

```bash
# 1. Configure environment
cp .env.example .env

# 2. Install Python dependencies
uv sync

# 3. Build frontend
cd frontend && npm install && npm run build && cd ..

# 4. Run the unified FastAPI + ADK server
uv run uvicorn backend.server:app --host 0.0.0.0 --port 8080 --reload
```

Open `http://localhost:8080` in your browser.

You can also inspect the ADK agent directly via ADK's developer UI:

```bash
uv run adk web .
```

## Deploying to Cloud Run (with IAP & GCS)

```bash
export PROJECT_ID="sergiu-demos"
export REGION="us-central1"
export GCS_BUCKET="sergiu-demos-step-through-photos"

gcloud run deploy step-through-photos \
  --source . \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --iap \
  --memory 4Gi \
  --cpu 2 \
  --timeout 900 \
  --set-env-vars "GOOGLE_GENAI_USE_VERTEXAI=TRUE,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,GOOGLE_CLOUD_LOCATION=global,GCS_BUCKET=$GCS_BUCKET"
```

## QA & Testing

The repository includes a 3-tier automated QA suite backed by 4 realistic life-event fixture photos in `tests/e2e/fixtures/`:

```bash
# 1. Unit tests (schemas, Nano Banana routing, FFmpeg stitching, FastAPI routes)
uv run pytest tests/unit -v

# 2. Live Vertex AI video generation & visual QA (Gemini 4 + Nano Banana + Omni 1.2 + FFmpeg)
uv run pytest tests/integration/test_live_pipeline.py -v -s

# 3. Playwright browser E2E UI QA (upload -> order -> pin person -> generate -> verify playback)
uv run pytest tests/e2e/test_ui_e2e.py -v
```

## Version

Current version: `0.2.1`

## License

- **Code**: Licensed under the **Apache License 2.0**. See [LICENSE](./LICENSE).
- **Documentation, sample images, diagrams, and non-code assets**: Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
