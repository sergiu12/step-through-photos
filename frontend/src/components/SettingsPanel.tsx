import { CheckCircle2, Circle, Play, ShieldCheck, Sliders } from "lucide-react";
import { AspectRatio, GenerationConfig, NanoBananaMode, PhotoItem } from "../api/client";

interface SettingsPanelProps {
  config: GenerationConfig;
  photos: PhotoItem[];
  onChangeConfig: (next: GenerationConfig) => void;
  onGenerate: () => void;
  isGenerating: boolean;
  error: string | null;
}

export function SettingsPanel({
  config,
  photos,
  onChangeConfig,
  onGenerate,
  isGenerating,
  error,
}: SettingsPanelProps) {
  const pinnedCount = photos.filter((p) => p.pin !== null).length;
  const pairCount = Math.max(0, photos.length - 1);
  const ready = photos.length >= 2 && pinnedCount === photos.length && !isGenerating;
  const estimatedDuration = pairCount * config.clip_duration_sec;

  return (
    <aside className="flex w-full flex-col gap-4 rounded-2xl border border-white/10 bg-[#111115] p-4 lg:w-80 lg:shrink-0">
      <div className="flex items-center gap-2 border-b border-white/10 pb-3">
        <Sliders className="h-4 w-4 text-amber-400" />
        <h2 className="text-sm font-semibold text-white">Director Controls</h2>
      </div>

      {/* Subject Name */}
      <div>
        <label className="block text-xs font-medium text-zinc-300">
          Person&apos;s Name <span className="text-zinc-500">(optional)</span>
        </label>
        <input
          type="text"
          value={config.subject_name}
          onChange={(e) => onChangeConfig({ ...config, subject_name: e.target.value })}
          placeholder="e.g., Daniel"
          data-testid="subject-name-input"
          className="mt-1.5 w-full rounded-lg border border-white/10 bg-zinc-950 px-3 py-2 text-xs text-white placeholder-zinc-500 focus:border-amber-400 focus:outline-none"
        />
      </div>

      {/* Aspect Ratio */}
      <div>
        <label className="block text-xs font-medium text-zinc-300">Video Aspect Ratio</label>
        <div className="mt-1.5 grid grid-cols-2 gap-1.5">
          {(["16:9", "9:16"] as AspectRatio[]).map((ratio) => (
            <button
              key={ratio}
              type="button"
              onClick={() => onChangeConfig({ ...config, aspect_ratio: ratio })}
              className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
                config.aspect_ratio === ratio
                  ? "border-amber-400 bg-amber-500/15 text-amber-300"
                  : "border-white/10 bg-zinc-950 text-zinc-400 hover:border-white/20"
              }`}
            >
              {ratio === "16:9" ? "16:9 Landscape" : "9:16 Portrait"}
            </button>
          ))}
        </div>
      </div>

      {/* Duration per transition */}
      <div>
        <div className="flex items-center justify-between">
          <label className="text-xs font-medium text-zinc-300">Duration per Pair</label>
          <span className="font-mono text-xs text-amber-400">
            {config.clip_duration_sec}s{" "}
            {pairCount > 0 && <span className="text-zinc-500">(~{estimatedDuration}s total)</span>}
          </span>
        </div>
        <input
          type="range"
          min={3}
          max={10}
          step={1}
          value={config.clip_duration_sec}
          onChange={(e) =>
            onChangeConfig({ ...config, clip_duration_sec: Number(e.target.value) })
          }
          className="mt-2 w-full accent-amber-500"
        />
        <div className="flex justify-between font-mono text-[10px] text-zinc-500">
          <span>3s</span>
          <span>Omni 1.2 range</span>
          <span>10s</span>
        </div>
      </div>

      {/* Nano Banana Mode */}
      <div>
        <label className="block text-xs font-medium text-zinc-300">
          Nano Banana Framing Model
        </label>
        <div className="mt-1.5 grid grid-cols-2 gap-1.5">
          {(
            [
              { id: "auto", label: "Auto (2.1 → Pro)" },
              { id: "pro", label: "Always Pro" },
            ] as { id: NanoBananaMode; label: string }[]
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => onChangeConfig({ ...config, nano_banana_mode: opt.id })}
              className={`rounded-lg border px-2.5 py-2 text-[11px] font-medium transition ${
                config.nano_banana_mode === opt.id
                  ? "border-indigo-400 bg-indigo-500/15 text-indigo-200"
                  : "border-white/10 bg-zinc-950 text-zinc-400 hover:border-white/20"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
        <p className="mt-1 text-[10px] text-zinc-500">
          Uses Nano Banana 2.1 by default; escalates to Nano Banana Pro for complex scenes.
        </p>
      </div>

      {/* Creative Direction */}
      <div>
        <label className="block text-xs font-medium text-zinc-300">
          Motion &amp; Mood Direction <span className="text-zinc-500">(optional)</span>
        </label>
        <textarea
          rows={3}
          value={config.style_prompt}
          onChange={(e) => onChangeConfig({ ...config, style_prompt: e.target.value })}
          placeholder="e.g., Warm 35mm documentary feel, natural candid movement and smooth handheld camera glides..."
          className="mt-1.5 w-full resize-none rounded-lg border border-white/10 bg-zinc-950 px-3 py-2 text-xs text-white placeholder-zinc-500 focus:border-amber-400 focus:outline-none"
        />
      </div>

      {/* Visual QA Toggle */}
      <label className="flex cursor-pointer items-center justify-between rounded-lg border border-white/10 bg-zinc-950/70 px-3 py-2">
        <span className="flex items-center gap-2 text-xs text-zinc-300">
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
          Gemini 4 Visual QA Critic
        </span>
        <input
          type="checkbox"
          checked={config.enable_visual_qa}
          onChange={(e) =>
            onChangeConfig({ ...config, enable_visual_qa: e.target.checked })
          }
          className="h-4 w-4 accent-emerald-500"
        />
      </label>

      {/* Readiness checklist */}
      <div className="space-y-1.5 rounded-xl border border-white/5 bg-zinc-950/80 p-3 text-xs">
        <div className="flex items-center gap-2">
          {photos.length >= 2 ? (
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <Circle className="h-3.5 w-3.5 text-zinc-600" />
          )}
          <span className={photos.length >= 2 ? "text-zinc-200" : "text-zinc-500"}>
            At least 2 photos uploaded ({photos.length})
          </span>
        </div>
        <div className="flex items-center gap-2">
          {photos.length >= 2 && pinnedCount === photos.length ? (
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <Circle className="h-3.5 w-3.5 text-zinc-600" />
          )}
          <span
            className={
              photos.length >= 2 && pinnedCount === photos.length
                ? "text-zinc-200"
                : "text-zinc-500"
            }
          >
            Person pinned in every photo ({pinnedCount}/{photos.length})
          </span>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-2.5 text-xs text-red-300">
          {error}
        </div>
      )}

      <button
        type="button"
        data-testid="generate-video-btn"
        disabled={!ready}
        onClick={onGenerate}
        className="mt-auto flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-amber-400 to-orange-500 px-4 py-3 text-sm font-semibold text-zinc-950 shadow-lg shadow-amber-500/20 transition hover:from-amber-300 hover:to-orange-400 disabled:cursor-not-allowed disabled:opacity-35"
      >
        <Play className="h-4 w-4 fill-current" />
        {isGenerating
          ? "Rendering in Parallel..."
          : `Generate Video (${pairCount} ${pairCount === 1 ? "Pair" : "Pairs"})`}
      </button>
    </aside>
  );
}
