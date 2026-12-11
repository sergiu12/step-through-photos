export type AspectRatio = "16:9" | "9:16";
export type NanoBananaMode = "auto" | "pro";

export interface SubjectPin {
  x: number;
  y: number;
}

export interface PhotoItem {
  id: string;
  filename: string;
  storage_key: string;
  width: number;
  height: number;
  order_index: number;
  pin: SubjectPin | null;
  prepared_storage_key?: string | null;
  prepared_model_used?: string | null;
}

export interface WorkflowMetadata {
  id: string;
  name: string;
  tagline: string;
  description: string;
  image_model: string;
  video_model: string;
  supports_multi_scene: boolean;
  stages: string[];
}

export interface PairProgress {
  pair_index: number;
  scene_type?:
    | "direct_transition"
    | "photo_exit"
    | "world_dissolve"
    | "world_morph"
    | "photo_entrance"
    | "env_evolution"
    | "subject_morph_arrival";
  title?: string;
  origin_photo_id: string;
  target_photo_id: string;
  start_frame_key?: string | null;
  end_frame_key?: string | null;
  start_frame_label?: string;
  end_frame_label?: string;
  status: "queued" | "framing" | "generating" | "qa_checking" | "retrying" | "ready" | "failed";
  nano_banana_model?: string | null;
  omni_model?: string | null;
  clip_storage_key?: string | null;
  duration_sec?: number | null;
  qa_passed?: boolean | null;
  qa_notes?: string | null;
  error?: string | null;
}

export interface GenerationConfig {
  workflow_id: string;
  subject_name: string;
  aspect_ratio: AspectRatio;
  clip_duration_sec: number;
  nano_banana_mode: NanoBananaMode;
  style_prompt: string;
  enable_visual_qa: boolean;
  include_world_dissolve_bridge: boolean;
  enable_camera_flash: boolean;
}

export interface ProjectState {
  id: string;
  name?: string;
  status:
    | "draft"
    | "analyzing"
    | "directing"
    | "preparing_frames"
    | "generating_clips"
    | "qa_checking"
    | "stitching"
    | "completed"
    | "failed";
  config: GenerationConfig;
  photos: PhotoItem[];
  subject_profile?: {
    subject_name: string;
    identity_summary: string;
  } | null;
  pairs: PairProgress[];
  final_video_key?: string | null;
  final_duration_sec?: number | null;
  started_at?: number | null;
  completed_at?: number | null;
  elapsed_sec?: number | null;
  estimated_total_sec?: number | null;
  stalled?: boolean;
  error?: string | null;
  activity_log: string[];
}

export function estimatePipelineDurationSec(
  numPhotos: number,
  config: GenerationConfig,
  maxParallelClips = 4
): number {
  if (numPhotos < 2) return 0;
  const parallel = Math.max(1, maxParallelClips);
  const numPairs = numPhotos - 1;
  const isFrozen = config.workflow_id === "frozen_world_walkthrough";

  const analyzeSec = 10 + 2 * numPhotos;
  const directSec = 10;
  let prepSec = 10;
  let scenesPerPair = 1;
  if (isFrozen) {
    const numBridgeKeyframes = config.include_world_dissolve_bridge ? numPairs : 0;
    prepSec =
      numBridgeKeyframes > 0
        ? Math.ceil(numBridgeKeyframes / parallel) * (config.enable_visual_qa ? 36 : 26)
        : 6;
    scenesPerPair = config.include_world_dissolve_bridge ? 2 : 1;
  }
  const totalScenes = numPairs * scenesPerPair;
  const clipWaves = Math.ceil(totalScenes / parallel);
  const videoSec = clipWaves * (config.enable_visual_qa ? 115 : 90);
  const stitchSec = 6 + 1.5 * totalScenes;
  return Math.round(analyzeSec + directSec + prepSec + videoSec + stitchSec);
}

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  if (mins === 0) return `${rem}s`;
  return `${mins}m ${String(rem).padStart(2, "0")}s`;
}

export function mediaUrl(projectId: string, storageKey: string): string {
  const prefix = `projects/${projectId}/`;
  const rel = storageKey.startsWith(prefix) ? storageKey.slice(prefix.length) : storageKey;
  return `/api/projects/${projectId}/media/${rel}`;
}

export interface UserIdentity {
  authenticated: boolean;
  email: string;
  auth_mode: "iap" | "local";
  logout_url: string | null;
}

export interface ProjectSummary {
  id: string;
  name?: string;
  status: ProjectState["status"];
  updated_at?: number | null;
  subject_name: string;
  workflow_id: string;
  photo_count: number;
  pinned_count: number;
  total_scenes: number;
  ready_scenes: number;
  has_final_video: boolean;
  thumbnail_key?: string | null;
}

export async function fetchCurrentUser(): Promise<UserIdentity> {
  const res = await fetch("/api/me");
  if (!res.ok) {
    return { authenticated: false, email: "local-dev", auth_mode: "local", logout_url: null };
  }
  return res.json();
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const res = await fetch("/api/projects");
  if (!res.ok) return [];
  return res.json();
}

export async function fetchProject(projectId: string): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}`);
  if (!res.ok) throw new Error(`Project not found (${res.status})`);
  return res.json();
}

export async function renameProject(projectId: string, name: string): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) throw new Error(`Failed to rename project (${res.status})`);
  return res.json();
}

export async function fetchWorkflows(): Promise<WorkflowMetadata[]> {
  const res = await fetch("/api/workflows");
  if (!res.ok) throw new Error(`Failed to fetch workflows (${res.status})`);
  return res.json();
}

export async function createProject(): Promise<ProjectState> {
  const res = await fetch("/api/projects", { method: "POST" });
  if (!res.ok) throw new Error(`Failed to create project (${res.status})`);
  return res.json();
}

export async function uploadPhotos(projectId: string, files: File[]): Promise<ProjectState> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  const res = await fetch(`/api/projects/${projectId}/photos`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Upload failed");
  }
  const data = await res.json();
  return data.project;
}

export async function deletePhoto(projectId: string, photoId: string): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}/photos/${photoId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("Failed to remove photo");
  return res.json();
}

export async function updateProject(
  projectId: string,
  payload: {
    order?: string[];
    pins?: Record<string, SubjectPin | null>;
    config?: GenerationConfig;
  }
): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}/photos`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Failed to update project");
  return res.json();
}

export async function startGeneration(projectId: string): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}/generate`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Failed to start generation");
  }
  return res.json();
}

export async function regeneratePair(
  projectId: string,
  pairIndex: number,
  extraDirection = ""
): Promise<ProjectState> {
  const res = await fetch(`/api/projects/${projectId}/pairs/${pairIndex}/regenerate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ extra_direction: extraDirection }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Failed to regenerate pair");
  }
  return res.json();
}

export function subscribeToProject(
  projectId: string,
  onState: (project: ProjectState, message: string) => void
): () => void {
  const es = new EventSource(`/api/projects/${projectId}/events`);
  es.onmessage = (event) => {
    try {
      const parsed = JSON.parse(event.data);
      if (parsed.project) {
        onState(parsed.project, parsed.message || "");
      }
    } catch {
      // Ignore keepalive or malformed frames
    }
  };
  return () => es.close();
}
