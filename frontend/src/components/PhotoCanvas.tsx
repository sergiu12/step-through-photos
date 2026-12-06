import React, { useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Crosshair, Upload } from "lucide-react";
import { mediaUrl, PhotoItem, SubjectPin } from "../api/client";
import { SAMPLE_DRAG_MIME, SamplePhoto } from "./SamplePhotosTray";

interface PhotoCanvasProps {
  projectId: string;
  photos: PhotoItem[];
  selectedIndex: number;
  onSelectIndex: (idx: number) => void;
  onPinChange: (photoId: string, pin: SubjectPin) => void;
  onUploadFiles: (files: File[]) => void;
  onDropSample: (sample: SamplePhoto) => void;
  isUploading: boolean;
}

export function PhotoCanvas({
  projectId,
  photos,
  selectedIndex,
  onSelectIndex,
  onPinChange,
  onUploadFiles,
  onDropSample,
  isUploading,
}: PhotoCanvasProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const list = e.target.files;
    if (list && list.length > 0) {
      onUploadFiles(Array.from(list));
      e.target.value = "";
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isDragOver) setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setIsDragOver(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const sampleRaw = e.dataTransfer.getData(SAMPLE_DRAG_MIME);
    if (sampleRaw) {
      try {
        const sample = JSON.parse(sampleRaw) as SamplePhoto;
        onDropSample(sample);
        return;
      } catch {
        // Fall through to file drop
      }
    }
    const files = Array.from(e.dataTransfer.files).filter((f) =>
      f.type.startsWith("image/")
    );
    if (files.length > 0) onUploadFiles(files);
  };

  const handleImageClick = (e: React.MouseEvent<HTMLImageElement>) => {
    const photo = photos[selectedIndex];
    if (!photo || !imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onPinChange(photo.id, { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) });
  };

  if (photos.length === 0) {
    return (
      <div
        data-testid="workspace-dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`studio-grid-bg flex min-h-[420px] flex-1 flex-col items-center justify-center rounded-2xl border border-dashed p-8 text-center transition ${
          isDragOver
            ? "border-amber-400 bg-amber-500/10 ring-2 ring-amber-400/30"
            : "border-white/15 bg-[#111115] hover:border-amber-500/40"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          multiple
          data-testid="photo-upload-input"
          onChange={handleFileInput}
          className="hidden"
        />
        <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl border border-amber-500/30 bg-amber-500/10 text-amber-400">
          <Upload className="h-7 w-7" />
        </div>
        <h2 className="text-xl font-semibold tracking-tight text-white">
          Upload your photo sequence
        </h2>
        <p className="mt-2 max-w-md text-sm text-zinc-400">
          Drop 2 or more photos that include the same person. You&apos;ll order them,
          point to that person in each photo, and generate every transition in parallel.
        </p>
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading}
          className="mt-6 inline-flex items-center gap-2 rounded-xl bg-amber-500 px-5 py-2.5 text-sm font-semibold text-zinc-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-400 disabled:opacity-50"
        >
          <Upload className="h-4 w-4" />
          {isUploading ? "Uploading..." : "Choose Photos"}
        </button>
        <div className="mt-8 grid max-w-lg grid-cols-3 gap-3 text-left text-xs text-zinc-400">
          <div className="rounded-lg border border-white/5 bg-zinc-900/70 p-3">
            <span className="font-mono text-[10px] text-amber-400">01</span>
            <p className="mt-1 font-medium text-zinc-200">Order scenes</p>
            <p className="mt-0.5 text-[11px]">Drag cards to arrange the story timeline.</p>
          </div>
          <div className="rounded-lg border border-white/5 bg-zinc-900/70 p-3">
            <span className="font-mono text-[10px] text-amber-400">02</span>
            <p className="mt-1 font-medium text-zinc-200">Point to person</p>
            <p className="mt-0.5 text-[11px]">Click directly on the person in each photo.</p>
          </div>
          <div className="rounded-lg border border-white/5 bg-zinc-900/70 p-3">
            <span className="font-mono text-[10px] text-amber-400">03</span>
            <p className="mt-1 font-medium text-zinc-200">Parallel render</p>
            <p className="mt-0.5 text-[11px]">Omni 1.2 renders all pairs at once &amp; stitches.</p>
          </div>
        </div>
      </div>
    );
  }

  const current = photos[selectedIndex] ?? photos[0];
  const src = mediaUrl(projectId, current.storage_key);

  return (
    <div
      data-testid="workspace-dropzone"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`flex flex-1 flex-col overflow-hidden rounded-2xl border bg-[#111115] transition ${
        isDragOver
          ? "border-amber-400 ring-2 ring-amber-400/30"
          : "border-white/10"
      }`}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        data-testid="photo-upload-input"
        onChange={handleFileInput}
        className="hidden"
      />

      {/* Stage toolbar */}
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <span className="rounded bg-zinc-800 px-2 py-0.5 font-mono text-xs font-semibold text-amber-400">
            {String(selectedIndex + 1).padStart(2, "0")} / {String(photos.length).padStart(2, "0")}
          </span>
          <span className="max-w-[220px] truncate text-xs text-zinc-300">
            {current.filename}
          </span>
          <span className="hidden font-mono text-[11px] text-zinc-500 sm:inline">
            {current.width}×{current.height}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {current.pin ? (
            <span
              data-testid="pin-coords"
              className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[11px] text-emerald-300"
            >
              <Crosshair className="h-3 w-3" />
              x:{current.pin.x.toFixed(2)} y:{current.pin.y.toFixed(2)}
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-300">
              <Crosshair className="h-3 w-3" />
              Click directly on the person to pin
            </span>
          )}

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-zinc-900 px-2.5 py-1 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800"
          >
            <Upload className="h-3.5 w-3.5" />
            Add Photos
          </button>
        </div>
      </div>

      {/* Interactive image stage */}
      <div className="studio-grid-bg relative flex min-h-[380px] flex-1 items-center justify-center p-4">
        <button
          type="button"
          aria-label="Previous photo"
          disabled={selectedIndex === 0}
          onClick={() => onSelectIndex(Math.max(0, selectedIndex - 1))}
          className="absolute left-3 z-10 flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-zinc-950/80 text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-30"
        >
          <ChevronLeft className="h-5 w-5" />
        </button>

        <div className="relative inline-block max-h-[520px] max-w-full overflow-hidden rounded-xl shadow-2xl ring-1 ring-white/10">
          <img
            ref={imgRef}
            src={src}
            alt={current.filename}
            data-testid="active-photo-canvas"
            onClick={handleImageClick}
            draggable={false}
            className="block max-h-[520px] max-w-full cursor-crosshair select-none object-contain"
          />

          {current.pin && (
            <>
              <div
                className="pin-halo pointer-events-none absolute h-12 w-12 rounded-full border-2 border-amber-400 bg-amber-400/20"
                style={{
                  left: `${current.pin.x * 100}%`,
                  top: `${current.pin.y * 100}%`,
                }}
              />
              <div
                data-testid="active-subject-pin"
                className="pointer-events-none absolute flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-amber-500 font-mono text-[11px] font-bold text-zinc-950 shadow-lg"
                style={{
                  left: `${current.pin.x * 100}%`,
                  top: `${current.pin.y * 100}%`,
                }}
              >
                {selectedIndex + 1}
              </div>
            </>
          )}
        </div>

        <button
          type="button"
          aria-label="Next photo"
          disabled={selectedIndex >= photos.length - 1}
          onClick={() => onSelectIndex(Math.min(photos.length - 1, selectedIndex + 1))}
          className="absolute right-3 z-10 flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-zinc-950/80 text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-30"
        >
          <ChevronRight className="h-5 w-5" />
        </button>
      </div>
    </div>
  );
}
