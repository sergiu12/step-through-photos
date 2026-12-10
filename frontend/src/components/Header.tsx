import { Clapperboard, Film, Sparkles, Wand2 } from "lucide-react";

interface HeaderProps {
  activeStep: "studio" | "generating" | "theater";
  canViewTheater: boolean;
  onSelectStep: (step: "studio" | "generating" | "theater") => void;
  isRunning: boolean;
}

export function Header({
  activeStep,
  canViewTheater,
  onSelectStep,
  isRunning,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#09090b]/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 to-orange-600 text-zinc-950 shadow-lg shadow-amber-500/20">
            <Clapperboard className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-white">
              Step Through Photos
            </h1>
            <p className="text-[11px] text-zinc-400">
              Parallel First-to-Last Frame Video Studio
            </p>
          </div>
        </div>

        {/* Center studio stepper */}
        <nav className="hidden items-center gap-1 rounded-full border border-white/10 bg-zinc-900/90 p-1 md:flex">
          <button
            type="button"
            onClick={() => onSelectStep("studio")}
            className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition ${
              activeStep === "studio"
                ? "bg-amber-500 text-zinc-950 shadow"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Film className="h-3.5 w-3.5" />
            1. Order &amp; Pin
          </button>
          <button
            type="button"
            onClick={() => onSelectStep("generating")}
            disabled={!isRunning && !canViewTheater}
            className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
              activeStep === "generating"
                ? "bg-indigo-500 text-white shadow"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Wand2 className="h-3.5 w-3.5" />
            2. Parallel Render
          </button>
          <button
            type="button"
            onClick={() => onSelectStep("theater")}
            disabled={!canViewTheater}
            className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
              activeStep === "theater"
                ? "bg-emerald-500 text-zinc-950 shadow"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            3. Theater &amp; Export
          </button>
        </nav>

        {/* Subtle model stack badges */}
        <div className="hidden items-center gap-1.5 font-mono text-[10px] text-zinc-400 lg:flex">
          <span className="rounded border border-white/10 bg-zinc-900 px-2 py-0.5 text-indigo-300">
            Gemini 4
          </span>
          <span className="rounded border border-white/10 bg-zinc-900 px-2 py-0.5 text-amber-300">
            Nano Banana 2.1 / 3
          </span>
          <span className="rounded border border-white/10 bg-zinc-900 px-2 py-0.5 text-emerald-300">
            Omni 1.2
          </span>
        </div>
      </div>
    </header>
  );
}
