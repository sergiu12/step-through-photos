import { useEffect, useState } from "react";
import {
  createProject,
  deletePhoto,
  fetchWorkflows,
  GenerationConfig,
  ProjectState,
  regeneratePair,
  startGeneration,
  SubjectPin,
  subscribeToProject,
  updateProject,
  uploadPhotos,
  WorkflowMetadata,
} from "./api/client";
import { Filmstrip } from "./components/Filmstrip";
import { GenerationMatrix } from "./components/GenerationMatrix";
import { Header } from "./components/Header";
import { PhotoCanvas } from "./components/PhotoCanvas";
import { SamplePhoto, SamplePhotosTray } from "./components/SamplePhotosTray";
import { SettingsPanel } from "./components/SettingsPanel";
import { VideoTheater } from "./components/VideoTheater";

const ACTIVE_STATUSES = new Set([
  "analyzing",
  "directing",
  "preparing_frames",
  "generating_clips",
  "qa_checking",
  "stitching",
]);

export function App() {
  const [project, setProject] = useState<ProjectState | null>(null);
  const [workflows, setWorkflows] = useState<WorkflowMetadata[]>([]);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [activeStep, setActiveStep] = useState<"studio" | "generating" | "theater">("studio");
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([createProject(), fetchWorkflows()])
      .then(([proj, wfs]) => {
        setProject(proj);
        setWorkflows(wfs);
      })
      .catch((err) => setError(err.message));
  }, []);

  // Subscribe to SSE whenever a project exists and is actively rendering
  const isRunning = Boolean(project && ACTIVE_STATUSES.has(project.status));
  useEffect(() => {
    if (!project?.id || !isRunning) return;
    const unsubscribe = subscribeToProject(project.id, (updated) => {
      setProject(updated);
      if (updated.status === "completed") {
        setActiveStep("theater");
      }
    });
    return unsubscribe;
  }, [project?.id, isRunning]);

  // Keyboard arrow navigation in Studio mode
  useEffect(() => {
    if (activeStep !== "studio" || !project || project.photos.length === 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === "ArrowLeft") {
        setSelectedIndex((i) => Math.max(0, i - 1));
      } else if (e.key === "ArrowRight") {
        setSelectedIndex((i) => Math.min(project.photos.length - 1, i + 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeStep, project]);

  const handleUploadFiles = async (files: File[]) => {
    if (!project) return;
    setIsUploading(true);
    setError(null);
    try {
      const updated = await uploadPhotos(project.id, files);
      setProject(updated);
      if (project.photos.length === 0) {
        setSelectedIndex(0);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setIsUploading(false);
    }
  };

  const handleAddSamples = async (samples: SamplePhoto[]) => {
    if (!project || samples.length === 0) return;
    setIsUploading(true);
    setError(null);
    try {
      const files = await Promise.all(
        samples.map(async (sample) => {
          const resp = await fetch(sample.url);
          if (!resp.ok) throw new Error(`Failed to load sample ${sample.filename}`);
          const blob = await resp.blob();
          return new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
        })
      );
      const updated = await uploadPhotos(project.id, files);
      setProject(updated);
      if (project.photos.length === 0) {
        setSelectedIndex(0);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load sample photos");
    } finally {
      setIsUploading(false);
    }
  };

  const handlePinChange = async (photoId: string, pin: SubjectPin) => {
    if (!project) return;
    setError(null);
    // Functional optimistic update so rapid clicks across photos never clobber each other
    setProject((prev) =>
      prev
        ? {
            ...prev,
            photos: prev.photos.map((p) => (p.id === photoId ? { ...p, pin } : p)),
          }
        : prev
    );
    try {
      await updateProject(project.id, { pins: { [photoId]: pin } });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save pin");
    }
  };

  const handleReorder = async (newOrderIds: string[]) => {
    if (!project) return;
    try {
      const updated = await updateProject(project.id, { order: newOrderIds });
      setProject(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reorder photos");
    }
  };

  const handleDeletePhoto = async (photoId: string) => {
    if (!project) return;
    try {
      const updated = await deletePhoto(project.id, photoId);
      setProject(updated);
      setSelectedIndex((idx) => Math.min(idx, Math.max(0, updated.photos.length - 1)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete photo");
    }
  };

  const handleChangeConfig = async (nextConfig: GenerationConfig) => {
    if (!project) return;
    setProject((prev) => (prev ? { ...prev, config: nextConfig } : prev));
    try {
      await updateProject(project.id, { config: nextConfig });
    } catch {
      // Ignore transient debounce errors
    }
  };

  const handleGenerate = async () => {
    if (!project) return;
    setError(null);
    try {
      await updateProject(project.id, { config: project.config });
      const started = await startGeneration(project.id);
      setProject(started);
      setActiveStep("generating");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start generation");
    }
  };

  const handleRegeneratePair = async (pairIndex: number, extraDirection: string) => {
    if (!project) return;
    setError(null);
    try {
      const started = await regeneratePair(project.id, pairIndex, extraDirection);
      setProject(started);
      setActiveStep("generating");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to regenerate pair");
    }
  };

  const canViewTheater = Boolean(project?.final_video_key);

  return (
    <div className="flex min-h-screen flex-col bg-[#09090b] text-zinc-100">
      <Header
        activeStep={activeStep}
        canViewTheater={canViewTheater}
        onSelectStep={setActiveStep}
        isRunning={isRunning}
      />

      <main className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col gap-4 p-5">
        {!project ? (
          <div className="flex flex-1 items-center justify-center text-sm text-zinc-400">
            Initializing Step Through Photos Studio...
          </div>
        ) : activeStep === "studio" ? (
          <>
            <div className="flex flex-1 flex-col gap-4 lg:flex-row">
              <PhotoCanvas
                projectId={project.id}
                photos={project.photos}
                selectedIndex={selectedIndex}
                onSelectIndex={setSelectedIndex}
                onPinChange={handlePinChange}
                onUploadFiles={handleUploadFiles}
                onDropSample={(sample) => handleAddSamples([sample])}
                isUploading={isUploading}
              />
              <SettingsPanel
                config={project.config}
                workflows={workflows}
                photos={project.photos}
                onChangeConfig={handleChangeConfig}
                onGenerate={handleGenerate}
                isGenerating={isRunning}
                error={error}
              />
            </div>
            <Filmstrip
              projectId={project.id}
              photos={project.photos}
              selectedIndex={selectedIndex}
              onSelectIndex={setSelectedIndex}
              onReorder={handleReorder}
              onDelete={handleDeletePhoto}
            />
            <SamplePhotosTray
              onAddSamples={handleAddSamples}
              isUploading={isUploading}
              compact={project.photos.length > 0}
            />
          </>
        ) : activeStep === "generating" ? (
          <GenerationMatrix
            project={project}
            onOpenTheater={() => setActiveStep("theater")}
          />
        ) : (
          <VideoTheater
            project={project}
            onBackToStudio={() => setActiveStep("studio")}
            onRegeneratePair={handleRegeneratePair}
            isBusy={isRunning}
          />
        )}
      </main>
    </div>
  );
}

export default App;
