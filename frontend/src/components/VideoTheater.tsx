import { useRef, useState } from "react";
import { ArrowLeft, Download, RefreshCw, ShieldCheck } from "lucide-react";
import { formatDuration, mediaUrl, ProjectState } from "../api/client";

interface VideoTheaterProps {
  project: ProjectState;
  onBackToStudio: () => void;
  onRegeneratePair: (pairIndex: number, extraDirection: string) => void;
  isBusy: boolean;
}

export function VideoTheater({
  project,
  onBackToStudio,
  onRegeneratePair,
  isBusy,
}: VideoTheaterProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [regenIdx, setRegenIdx] = useState<number | null>(null);
  const [extraNote, setExtraNote] = useState("");

  if (!project.final_video_key) return null;
  const videoSrc = `${mediaUrl(project.id, project.final_video_key)}?v=${project.activity_log.length}`;

  // Compute cumulative chapter start timestamps for quick scene jumping
  const chapters = project.pairs.reduce<
    { index: number; label: string; start: number; duration: number }[]
  >((acc, pair) => {
    const prev = acc[acc.length - 1];
    const start = prev ? prev.start + prev.duration : 0;
    acc.push({
      index: pair.pair_index,
      label: pair.title || `Scene ${pair.pair_index + 1}`,
      start,
      duration: pair.duration_sec || 5,
    });
    return acc;
  }, []);

  const seekTo = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec;
      videoRef.current.play().catch(() => {});
    }
  };

  return (
    <div className="space-y-6">
      {/* Main Theater Player */}
      <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#111115]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 px-5 py-3.5">
          <div>
            <h2 className="text-base font-semibold text-white">Final Stitched Video</h2>
            <p className="text-xs text-zinc-400">
              {project.pairs.length} seamless transitions ·{" "}
              {project.final_duration_sec ? `${project.final_duration_sec.toFixed(1)}s` : "Ready"}{" "}
              · {project.config.aspect_ratio}
              {project.elapsed_sec ? ` · Rendered in ${formatDuration(project.elapsed_sec)}` : ""}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onBackToStudio}
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-zinc-900 px-3.5 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Studio
            </button>
            <a
              href={mediaUrl(project.id, project.final_video_key)}
              download={`step-through-${project.id}.mp4`}
              data-testid="download-video-link"
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-400"
            >
              <Download className="h-3.5 w-3.5" />
              Download MP4
            </a>
          </div>
        </div>

        <div className="flex justify-center bg-black p-4">
          <video
            ref={videoRef}
            src={videoSrc}
            controls
            playsInline
            data-testid="final-video-player"
            className="max-h-[560px] w-full max-w-4xl rounded-xl"
          />
        </div>

        {/* Scene chapter jump bar */}
        <div className="flex flex-wrap items-center gap-2 border-t border-white/10 bg-zinc-950/80 px-5 py-3">
          <span className="text-[11px] font-medium text-zinc-500">Jump to transition:</span>
          {chapters.map((ch) => (
            <button
              key={ch.index}
              type="button"
              onClick={() => seekTo(ch.start)}
              className="rounded-lg border border-white/10 bg-zinc-900 px-2.5 py-1 font-mono text-[11px] text-zinc-200 transition hover:border-amber-400 hover:text-amber-300"
            >
              {ch.label} ({ch.start.toFixed(1)}s)
            </button>
          ))}
        </div>
      </div>

      {/* Individual Clips & Single-Pair Regeneration */}
      <div className="rounded-2xl border border-white/10 bg-[#111115] p-5">
        <h3 className="text-sm font-semibold text-white">Individual Scene Clips</h3>
        <p className="mt-0.5 text-xs text-zinc-400">
          Want to tweak one transition? Regenerate any single pair without re-rendering the rest.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          {project.pairs.map((pair) => (
            <div
              key={pair.pair_index}
              className="flex flex-col overflow-hidden rounded-xl border border-white/10 bg-zinc-950"
            >
              {pair.clip_storage_key && (
                <video
                  src={mediaUrl(project.id, pair.clip_storage_key)}
                  controls
                  playsInline
                  muted
                  className="aspect-video w-full bg-black object-contain"
                />
              )}
              <div className="flex flex-1 flex-col gap-2 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-white">
                    {pair.title || `Scene ${pair.pair_index + 1}`}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    {pair.duration_sec ? `${pair.duration_sec}s` : "Ready"}
                  </span>
                </div>

                {regenIdx === pair.pair_index ? (
                  <div className="space-y-2">
                    <input
                      type="text"
                      value={extraNote}
                      onChange={(e) => setExtraNote(e.target.value)}
                      placeholder="Optional tweak (e.g., slower turn, warmer transition)..."
                      className="w-full rounded-lg border border-white/10 bg-zinc-900 px-2.5 py-1.5 text-xs text-white placeholder-zinc-500 focus:border-amber-400 focus:outline-none"
                    />
                    <div className="flex gap-1.5">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => {
                          onRegeneratePair(pair.pair_index, extraNote);
                          setRegenIdx(null);
                          setExtraNote("");
                        }}
                        className="flex-1 rounded-lg bg-amber-500 px-2.5 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-amber-400 disabled:opacity-40"
                      >
                        Re-render &amp; Re-stitch
                      </button>
                      <button
                        type="button"
                        onClick={() => setRegenIdx(null)}
                        className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-zinc-400 hover:text-white"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => setRegenIdx(pair.pair_index)}
                    className="mt-auto inline-flex items-center justify-center gap-1.5 rounded-lg border border-white/10 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-amber-400/50 hover:text-amber-300 disabled:opacity-40"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Regenerate This Pair
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
