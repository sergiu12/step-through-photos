import { useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Clock,
  Loader2,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  estimatePipelineDurationSec,
  formatDuration,
  mediaUrl,
  ProjectState,
} from "../api/client";

interface GenerationMatrixProps {
  project: ProjectState;
  onOpenTheater: () => void;
  onResumeGeneration: () => void;
}

const STAGE_STEPS = [
  { id: "analyzing", label: "Gemini 4 Subject Analysis" },
  { id: "directing", label: "Storyboard & Routing" },
  { id: "preparing_frames", label: "Nano Banana Prep" },
  { id: "generating_clips", label: "Omni 1.2 Parallel Render" },
  { id: "stitching", label: "FFmpeg Stitch" },
  { id: "completed", label: "Complete" },
];

export function GenerationMatrix({
  project,
  onOpenTheater,
  onResumeGeneration,
}: GenerationMatrixProps) {
  const photoById = Object.fromEntries(project.photos.map((p) => [p.id, p]));
  const currentStageIdx = STAGE_STEPS.findIndex((s) => s.id === project.status);
  const isFinished =
    project.status === "completed" || project.status === "failed" || Boolean(project.stalled);

  // Live 1-second timer tick while pipeline is active
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (isFinished) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [isFinished]);

  const estimatedTotalSec =
    project.estimated_total_sec ||
    estimatePipelineDurationSec(project.photos.length, project.config);
  const elapsedSec =
    project.elapsed_sec ??
    (project.started_at ? Math.max(0, nowSec - project.started_at) : 0);
  const remainingSec = Math.max(0, estimatedTotalSec - elapsedSec);

  // Blend real stage/scene progress with smooth time-based progress (capped at 96% until done)
  let progressPct = 0;
  if (project.status === "completed") {
    progressPct = 100;
  } else if (project.status === "failed") {
    progressPct = Math.min(96, Math.round((elapsedSec / Math.max(1, estimatedTotalSec)) * 100));
  } else {
    const readyCount = project.pairs.filter((p) => p.status === "ready").length;
    const totalPairs = Math.max(1, project.pairs.length);
    let stageProgress = 0.04;
    if (project.status === "analyzing") stageProgress = 0.06;
    else if (project.status === "directing") stageProgress = 0.12;
    else if (project.status === "preparing_frames") stageProgress = 0.22;
    else if (project.status === "generating_clips" || project.status === "qa_checking") {
      stageProgress = 0.25 + 0.65 * (readyCount / totalPairs);
    } else if (project.status === "stitching") stageProgress = 0.94;

    const timeProgress = Math.min(0.95, elapsedSec / Math.max(1, estimatedTotalSec));
    progressPct = Math.min(96, Math.max(3, Math.round(Math.max(stageProgress, timeProgress) * 100)));
  }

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

        {/* Live Timer & Estimated Progress Bar */}
        <div className="mt-4 rounded-xl border border-white/10 bg-zinc-950/80 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-3 font-mono">
              <span
                data-testid="elapsed-timer"
                className="inline-flex items-center gap-1.5 font-semibold text-white"
              >
                <Clock className="h-3.5 w-3.5 text-amber-400" />
                Elapsed: {formatDuration(elapsedSec)}
              </span>
              {estimatedTotalSec > 0 && (
                <span className="text-zinc-400">
                  Est. total: ~{formatDuration(estimatedTotalSec)}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px]">
              <span className="text-zinc-400">
                {project.status === "completed"
                  ? "Finished"
                  : project.status === "failed"
                  ? "Stopped"
                  : remainingSec > 5
                  ? `~${formatDuration(remainingSec)} remaining`
                  : "Wrapping up..."}
              </span>
              <span
                data-testid="progress-percent"
                className={`font-semibold ${
                  project.status === "completed" ? "text-emerald-400" : "text-amber-300"
                }`}
              >
                {progressPct}%
              </span>
            </div>
          </div>

          <div
            role="progressbar"
            aria-valuenow={progressPct}
            aria-valuemin={0}
            aria-valuemax={100}
            data-testid="generation-progress-bar"
            className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-zinc-800"
          >
            <div
              className={`h-full rounded-full transition-all duration-700 ease-out ${
                project.status === "completed"
                  ? "bg-emerald-500"
                  : project.status === "failed"
                  ? "bg-red-500"
                  : "bg-gradient-to-r from-amber-400 via-orange-500 to-indigo-500"
              }`}
              style={{ width: `${progressPct}%` }}
            />
          </div>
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

        {project.stalled && !project.error && (
          <div
            data-testid="stalled-recovery-banner"
            className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200"
          >
            <span>
              Generation was interrupted by a server restart. All uploaded photos, clean plates, and{" "}
              <strong>
                {project.pairs.filter((p) => p.status === "ready").length}/{project.pairs.length}
              </strong>{" "}
              completed scenes are saved.
            </span>
            <button
              type="button"
              data-testid="resume-generation-btn"
              onClick={onResumeGeneration}
              className="shrink-0 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
            >
              Resume From Where It Stopped
            </button>
          </div>
        )}

        {project.stalled && !project.error && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
            <span>
              Generation was interrupted (server restart or disconnect). All uploaded photos,
              clean plates, and completed clips are saved — click Resume to pick up right where it
              left off.
            </span>
            <button
              type="button"
              data-testid="resume-stalled-btn"
              onClick={onResumeGeneration}
              className="shrink-0 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
            >
              Resume From Saved Progress
            </button>
          </div>
        )}

        {project.stalled && !project.error && (
          <div
            data-testid="stalled-recovery-banner"
            className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200"
          >
            <span>
              Generation was interrupted by a server restart or disconnect. All uploaded photos,
              clean plates, and{" "}
              <strong>
                {project.pairs.filter((p) => p.status === "ready").length}/{project.pairs.length}
              </strong>{" "}
              completed scenes are saved.
            </span>
            <button
              type="button"
              data-testid="resume-stalled-btn"
              onClick={onResumeGeneration}
              className="shrink-0 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
            >
              Resume From Saved Progress
            </button>
          </div>
        )}

        {project.error && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
            <div className="flex items-start gap-2">
              <XCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{project.error}</span>
            </div>
            <button
              type="button"
              data-testid="resume-generation-btn"
              onClick={onResumeGeneration}
              className="shrink-0 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-amber-400"
            >
              Resume From Saved Progress
            </button>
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
