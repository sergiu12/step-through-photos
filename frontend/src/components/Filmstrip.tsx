import React, { useState } from "react";
import { ArrowLeft, ArrowRight, CheckCircle2, CircleAlert, Trash2 } from "lucide-react";
import { mediaUrl, PhotoItem } from "../api/client";

interface FilmstripProps {
  projectId: string;
  photos: PhotoItem[];
  selectedIndex: number;
  onSelectIndex: (idx: number) => void;
  onReorder: (newOrderIds: string[]) => void;
  onDelete: (photoId: string) => void;
}

export function Filmstrip({
  projectId,
  photos,
  selectedIndex,
  onSelectIndex,
  onReorder,
  onDelete,
}: FilmstripProps) {
  const [dragIndex, setDragIndex] = useState<number | null>(null);

  if (photos.length === 0) return null;

  const moveItem = (from: number, to: number) => {
    if (from === to || to < 0 || to >= photos.length) return;
    const next = [...photos];
    const [moved] = next.splice(from, 1);
    next.splice(to, 0, moved);
    onReorder(next.map((p) => p.id));
    onSelectIndex(to);
  };

  return (
    <div className="rounded-2xl border border-white/10 bg-[#111115] p-3.5">
      <div className="mb-2.5 flex items-center justify-between px-1">
        <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
          Storyboard Sequence ({photos.length} photos · {Math.max(0, photos.length - 1)} parallel transitions)
        </span>
        <span className="text-[11px] text-zinc-500">
          Drag cards or use arrows to reorder
        </span>
      </div>

      <div className="flex items-center gap-2 overflow-x-auto pb-1">
        {photos.map((photo, idx) => {
          const isSelected = idx === selectedIndex;
          const isPinned = Boolean(photo.pin);
          return (
            <React.Fragment key={photo.id}>
              <div
                draggable
                data-testid={`filmstrip-card-${idx}`}
                onDragStart={() => setDragIndex(idx)}
                onDragOver={(e) => e.preventDefault()}
                onDrop={() => {
                  if (dragIndex !== null && dragIndex !== idx) {
                    moveItem(dragIndex, idx);
                  }
                  setDragIndex(null);
                }}
                onClick={() => onSelectIndex(idx)}
                className={`group relative flex w-44 shrink-0 cursor-pointer flex-col overflow-hidden rounded-xl border transition ${
                  isSelected
                    ? "border-amber-400 bg-zinc-900 shadow-lg shadow-amber-500/10"
                    : "border-white/10 bg-zinc-950/70 hover:border-white/25"
                }`}
              >
                <div className="relative h-24 w-full overflow-hidden bg-zinc-900">
                  <img
                    src={mediaUrl(projectId, photo.storage_key)}
                    alt={photo.filename}
                    className="h-full w-full object-cover"
                    draggable={false}
                  />
                  {photo.pin && (
                    <div
                      className="pointer-events-none absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white bg-amber-400 shadow"
                      style={{
                        left: `${photo.pin.x * 100}%`,
                        top: `${photo.pin.y * 100}%`,
                      }}
                    />
                  )}
                  <span className="absolute left-1.5 top-1.5 rounded bg-zinc-950/85 px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                    {String(idx + 1).padStart(2, "0")}
                  </span>
                  <button
                    type="button"
                    aria-label={`Remove photo ${idx + 1}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(photo.id);
                    }}
                    className="absolute right-1.5 top-1.5 rounded bg-zinc-950/80 p-1 text-zinc-400 opacity-0 transition hover:text-red-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>

                <div className="flex items-center justify-between px-2 py-1.5">
                  {isPinned ? (
                    <span
                      data-testid={`pin-badge-${idx}`}
                      className="inline-flex items-center gap-1 text-[10px] font-medium text-emerald-400"
                    >
                      <CheckCircle2 className="h-3 w-3" />
                      Pinned
                    </span>
                  ) : (
                    <span
                      data-testid={`pin-badge-${idx}`}
                      className="inline-flex items-center gap-1 text-[10px] font-medium text-amber-400"
                    >
                      <CircleAlert className="h-3 w-3" />
                      Pin person
                    </span>
                  )}

                  <div className="flex items-center gap-0.5">
                    <button
                      type="button"
                      aria-label={`Move photo ${idx + 1} left`}
                      data-testid={`move-left-${idx}`}
                      disabled={idx === 0}
                      onClick={(e) => {
                        e.stopPropagation();
                        moveItem(idx, idx - 1);
                      }}
                      className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white disabled:opacity-25"
                    >
                      <ArrowLeft className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Move photo ${idx + 1} right`}
                      data-testid={`move-right-${idx}`}
                      disabled={idx === photos.length - 1}
                      onClick={(e) => {
                        e.stopPropagation();
                        moveItem(idx, idx + 1);
                      }}
                      className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white disabled:opacity-25"
                    >
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              </div>

              {idx < photos.length - 1 && (
                <div className="flex shrink-0 flex-col items-center text-zinc-600">
                  <ArrowRight className="h-4 w-4" />
                  <span className="font-mono text-[9px]">P{idx + 1}</span>
                </div>
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
}
