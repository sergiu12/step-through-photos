import { useEffect, useState } from "react";
import {
  createProject,
  deletePhoto,
  fetchCurrentUser,
  fetchProject,
  fetchWorkflows,
  GenerationConfig,
  listProjects,
  ProjectState,
  ProjectSummary,
  regeneratePair,
  renameProject,
  startGeneration,
  SubjectPin,
  subscribeToProject,
  updateProject,
  uploadPhotos,
  UserIdentity,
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

const STORAGE_LAST_PROJECT_KEY = "stp_last_project_id";

function persistProjectInUrl(projectId: string) {
  try {
    window.localStorage.setItem(STORAGE_LAST_PROJECT_KEY, projectId);
    const url = new URL(window.location.href);
    url.searchParams.set("project", projectId);
    window.history.replaceState({}, "", url.toString());
  } catch {
    // Ignore storage/history restrictions
  }
}

export function App() {
  const [project, setProject] = useState<ProjectState | null>(null);
  const [user, setUser] = useState<UserIdentity | null>(null);
  const [savedProjects, setSavedProjects] = useState<ProjectSummary[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowMetadata[]>([]);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [activeStep, setActiveStep] = useState<"studio" | "generating" | "theater">("studio");
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSavedProjects = async () => {
    const list = await listProjects().catch(() => []);
    setSavedProjects(list);
  };

  const applyLoadedProject = (proj: ProjectState) => {
    setProject(proj);
    setSelectedIndex(0);
    setError(null);
    persistProjectInUrl(proj.id);
    if (ACTIVE_STATUSES.has(proj.status)) {
      setActiveStep("generating");
    } else if (proj.status === "completed" && proj.final_video_key) {
      setActiveStep("theater");
    } else if (proj.status === "failed" && proj.pairs.length > 0) {
      setActiveStep("generating");
    } else {
      setActiveStep("studio");
    }
  };

  useEffect(() => {
    const bootstrap = async () => {
      try {
        const [me, wfs, existingList] = await Promise.all([
          fetchCurrentUser(),
          fetchWorkflows(),
          listProjects(),
        ]);
        setUser(me);
        setWorkflows(wfs);
        setSavedProjects(existingList);

        // Resume order: ?project=<id> -> localStorage -> most recent non-empty project -> new project
        const urlId = new URLSearchParams(window.location.search).get("project");
        const storedId = window.localStorage.getItem(STORAGE_LAST_PROJECT_KEY);
        const recentNonEmpty = existingList.find((p) => p.photo_count > 0)?.id;
        const candidateId = urlId || storedId || recentNonEmpty;

        if (candidateId) {
          try {
            const restored = await fetchProject(candidateId);
            applyLoadedProject(restored);
            return;
          } catch {
            // Fall through to create new project
          }
        }
        const created = await createProject();
        applyLoadedProject(created);
        await refreshSavedProjects();
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to initialize studio");
      }
    };
    bootstrap();
  }, []);

  // Subscribe to SSE + resilient 5s polling fallback whenever project is actively rendering
  const isRunning = Boolean(project && ACTIVE_STATUSES.has(project.status) && !project.stalled);
  useEffect(() => {
    if (!project?.id || !isRunning) return;
    const unsubscribe = subscribeToProject(project.id, (updated) => {
      setProject(updated);
      if (updated.status === "completed") {
        setActiveStep("theater");
        refreshSavedProjects();
      }
    });
    const pollId = window.setInterval(async () => {
      try {
        const latest = await fetchProject(project.id);
        setProject(latest);
        if (latest.status === "completed") {
          setActiveStep("theater");
          refreshSavedProjects();
        }
      } catch {
        // Ignore transient reconnect errors
      }
    }, 5000);
    return () => {
      unsubscribe();
      window.clearInterval(pollId);
    };
  }, [project?.id, isRunning]);

  const handleSelectProject = async (projectId: string) => {
    try {
      const loaded = await fetchProject(projectId);
      applyLoadedProject(loaded);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load project");
    }
  };

  const handleNewProject = async () => {
    try {
      const created = await createProject();
      applyLoadedProject(created);
      await refreshSavedProjects();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create new project");
    }
  };

  const handleRenameProject = async (name: string) => {
    if (!project) return;
    setProject((prev) => (prev ? { ...prev, name } : prev));
    try {
      const updated = await renameProject(project.id, name);
      setProject(updated);
      await refreshSavedProjects();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename project");
    }
  };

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
        user={user}
        currentProjectId={project?.id}
        currentProjectName={project?.name}
        savedProjects={savedProjects}
        onSelectProject={handleSelectProject}
        onNewProject={handleNewProject}
        onRenameProject={handleRenameProject}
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
            onResumeGeneration={handleGenerate}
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
