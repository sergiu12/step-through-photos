import { ArrowRight, CheckCircle2, Loader2, ShieldCheck, Sparkles, XCircle } from "lucide-react";
import { mediaUrl, ProjectState } from "../api/client";

interface GenerationMatrixProps {
  project: ProjectState;
  onOpenTheater: () => void;
}

const STAGE_STEPS = [
  { id: "analyzing", label: "Gemini 4 Subject Analysis" },
  { id: "directing", label: "Storyboard & Routing" },
  { id: "preparing_frames", label: "Nano Banana Prep" },
  { id: "generating_clips", label: "Omni 1.2 Parallel Render" },
  { id: "stitching", label: "FFmpeg Stitch" },
  { id: "completed", label: "Complete" },
];

export function GenerationMatrix({ project, onOpenTheater }: GenerationMatrixProps) {
  const photoById = Object.fromEntries(project.photos.map((p) => [p.id, p]));
  const currentStageIdx = STAGE_STEPS.findIndex((s) => s.id === project.status);

  return (
    <div className="space-y-6">
      {/* Pipeline stepper */}
      <div className="rounded-2xl border border-white/10 bg-[#111115] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white">
              ADK Parallel Generation Pipeline
            </h2>
            <p className="mt-0.5 text-xs text-zinc-400">
              {project.subject_profile
                ? `Subject locked: ${project.subject_profile.subject_name} — ${project.subject_profile.identity_summary}`
                : "Analyzing subject identity across your photos..."}
            </p>
          </div>
          {project.status === "completed" && (
            <button
              type="button"
              onClick={onOpenTheater}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 shadow transition hover:bg-emerald-400"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Watch Final Video
            </button>
          )}
        </div>

        <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          {STAGE_STEPS.map((step, idx) => {
            const done = currentStageIdx > idx || project.status === "completed";
            const active = currentStageIdx === idx && project.status !== "completed";
            return (
              <div
                key={step.id}
                className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-[11px] font-medium ${
                  done
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : active
                    ? "border-indigo-400/50 bg-indigo-500/15 text-indigo-200"
                    : "border-white/5 bg-zinc-950/60 text-zinc-500"
                }`}
              >
                {done ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                ) : active ? (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
                ) : (
                  <span className="h-2 w-2 shrink-0 rounded-full bg-zinc-700" />
                )}
                <span className="truncate">{step.label}</span>
              </div>
            );
          })}
        </div>

        {project.error && (
          <div className="mt-4 flex items-start gap-2 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
            <XCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{project.error}</span>
          </div>
        )}
      </div>

      {/* Parallel pair progress cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {project.pairs.map((pair) => {
          const origin = photoById[pair.origin_photo_id];
          const target = photoById[pair.target_photo_id];
          const startKey = pair.start_frame_key || origin?.storage_key;
          const endKey = pair.end_frame_key || target?.storage_key;
          return (
            <div
              key={pair.pair_index}
              data-testid={`pair-card-${pair.pair_index}`}
              className="flex flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#111115]"
            >
              <div className="flex items-center justify-between border-b border-white/10 px-3.5 py-2.5">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs font-semibold text-white">
                    {pair.title || `Scene ${pair.pair_index + 1}`}
                  </span>
                  {pair.scene_type && pair.scene_type !== "direct_transition" && (
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[9px] uppercase text-amber-300">
                      {pair.scene_type.replace("_", " ")}
                    </span>
                  )}
                </div>
                <span
                  data-testid={`pair-status-${pair.pair_index}`}
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase ${
                    pair.status === "ready"
                      ? "bg-emerald-500/15 text-emerald-300"
                      : pair.status === "failed"
                      ? "bg-red-500/15 text-red-300"
                      : "bg-indigo-500/15 text-indigo-300"
                  }`}
                >
                  {pair.status !== "ready" && pair.status !== "failed" && (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  )}
                  {pair.status}
                </span>
              </div>

              {/* Start -> End keyframes (shows Nano Banana 3 clean plates / staging!) or preview video */}
              {pair.clip_storage_key ? (
                <video
                  src={mediaUrl(project.id, pair.clip_storage_key)}
                  controls
                  playsInline
                  muted
                  className="aspect-video w-full bg-black object-contain"
                />
              ) : (
                <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 bg-zinc-950 p-3">
                  {startKey && (
                    <div className="space-y-1">
                      <img
                        src={mediaUrl(project.id, startKey)}
                        alt={pair.start_frame_label || "Start frame"}
                        className="aspect-video w-full rounded-lg object-cover ring-1 ring-white/10"
                      />
                      {pair.start_frame_label && (
                        <p className="truncate text-center font-mono text-[9px] text-zinc-500">
                          {pair.start_frame_label}
                        </p>
                      )}
                    </div>
                  )}
                  <ArrowRight className="h-4 w-4 text-amber-400" />
                  {endKey && (
                    <div className="space-y-1">
                      <img
                        src={mediaUrl(project.id, endKey)}
                        alt={pair.end_frame_label || "End frame"}
                        className="aspect-video w-full rounded-lg object-cover ring-1 ring-white/10"
                      />
                      {pair.end_frame_label && (
                        <p className="truncate text-center font-mono text-[9px] text-zinc-500">
                          {pair.end_frame_label}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-[11px] text-zinc-400">
                <span className="font-mono text-[10px] text-zinc-500">
                  {pair.omni_model || "gemini-omni-1.2-flash"}
                </span>
                {pair.qa_passed !== null && pair.qa_passed !== undefined && (
                  <span className="inline-flex items-center gap-1 text-emerald-400">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    {pair.duration_sec ? `${pair.duration_sec}s` : "QA Verified"}
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Live ADK activity log */}
      <div className="rounded-2xl border border-white/10 bg-[#111115] p-4">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          ADK Agent Activity Feed
        </h3>
        <div className="mt-2 max-h-44 space-y-1 overflow-y-auto font-mono text-[11px] text-zinc-300">
          {project.activity_log.map((line, i) => (
            <div key={i} className="flex gap-2">
              <span className="text-zinc-600">{String(i + 1).padStart(2, "0")}</span>
              <span>{line}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
