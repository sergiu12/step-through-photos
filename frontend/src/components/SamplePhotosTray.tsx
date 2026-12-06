import React from "react";
import { GripVertical, Plus, Sparkles } from "lucide-react";

export interface SamplePhoto {
  id: string;
  filename: string;
  url: string;
  label: string;
  caption: string;
}

export const SAMPLE_PHOTOS: SamplePhoto[] = [
  {
    id: "sample-01",
    filename: "01-graduation-milestone.jpg",
    url: "/samples/01-graduation-milestone.jpg",
    label: "01 · Graduation",
    caption: "Daniel celebrating in university courtyard",
  },
  {
    id: "sample-02",
    filename: "02-bistro-dinner-toast.jpg",
    url: "/samples/02-bistro-dinner-toast.jpg",
    label: "02 · Bistro Toast",
    caption: "Daniel raising a glass with friends",
  },
  {
    id: "sample-03",
    filename: "03-coastal-hike-overlook.jpg",
    url: "/samples/03-coastal-hike-overlook.jpg",
    label: "03 · Coastal Hike",
    caption: "Daniel on golden-hour coastal trail",
  },
  {
    id: "sample-04",
    filename: "04-new-home-celebration.jpg",
    url: "/samples/04-new-home-celebration.jpg",
    label: "04 · New Home",
    caption: "Daniel holding new apartment keys",
  },
];

export const SAMPLE_DRAG_MIME = "application/x-step-through-sample";

interface SamplePhotosTrayProps {
  onAddSamples: (samples: SamplePhoto[]) => void;
  isUploading: boolean;
  compact?: boolean;
}

export function SamplePhotosTray({
  onAddSamples,
  isUploading,
  compact = false,
}: SamplePhotosTrayProps) {
  const handleDragStart = (e: React.DragEvent, sample: SamplePhoto) => {
    e.dataTransfer.setData(SAMPLE_DRAG_MIME, JSON.stringify(sample));
    e.dataTransfer.effectAllowed = "copy";
  };

  return (
    <div
      data-testid="sample-photos-tray"
      className="rounded-2xl border border-white/10 bg-[#111115] p-3.5"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2">
          <Sparkles className="h-3.5 w-3.5 text-amber-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
            Sample Story Photos — Drag into workspace
          </span>
          <span className="hidden text-[11px] text-zinc-500 sm:inline">
            (No photos handy? Try Daniel&apos;s 4 life-event photos)
          </span>
        </div>
        <button
          type="button"
          data-testid="load-all-samples-btn"
          disabled={isUploading}
          onClick={() => onAddSamples(SAMPLE_PHOTOS)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-semibold text-amber-300 transition hover:bg-amber-500/20 disabled:opacity-40"
        >
          <Plus className="h-3 w-3" />
          Add All 4 Samples
        </button>
      </div>

      <div
        className={`grid gap-2.5 ${
          compact ? "grid-cols-2 sm:grid-cols-4" : "grid-cols-2 sm:grid-cols-4"
        }`}
      >
        {SAMPLE_PHOTOS.map((sample) => (
          <div
            key={sample.id}
            draggable
            data-testid={`sample-card-${sample.id}`}
            onDragStart={(e) => handleDragStart(e, sample)}
            className="group relative flex cursor-grab flex-col overflow-hidden rounded-xl border border-white/10 bg-zinc-950/80 transition hover:border-amber-400/50 active:cursor-grabbing"
          >
            <div className="relative aspect-video w-full overflow-hidden bg-zinc-900">
              <img
                src={sample.url}
                alt={sample.caption}
                draggable={false}
                className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
              />
              <div className="absolute left-1.5 top-1.5 flex items-center gap-1 rounded bg-zinc-950/80 px-1.5 py-0.5 text-[10px] font-medium text-zinc-200">
                <GripVertical className="h-3 w-3 text-zinc-400" />
                {sample.label}
              </div>
              <button
                type="button"
                aria-label={`Add ${sample.label}`}
                data-testid={`add-${sample.id}`}
                disabled={isUploading}
                onClick={() => onAddSamples([sample])}
                className="absolute bottom-1.5 right-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-amber-500 text-zinc-950 shadow transition hover:bg-amber-400 disabled:opacity-40"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
            {!compact && (
              <p className="truncate px-2 py-1.5 text-[11px] text-zinc-400">
                {sample.caption}
              </p>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
