import { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  Clapperboard,
  Film,
  FolderOpen,
  LogIn,
  LogOut,
  Pencil,
  Plus,
  Sparkles,
  User,
  Wand2,
} from "lucide-react";
import { ProjectSummary, UserIdentity } from "../api/client";
import pkg from "../../package.json";

interface HeaderProps {
  activeStep: "studio" | "generating" | "theater";
  canViewTheater: boolean;
  onSelectStep: (step: "studio" | "generating" | "theater") => void;
  isRunning: boolean;
  user: UserIdentity | null;
  currentProjectId?: string;
  currentProjectName?: string;
  savedProjects: ProjectSummary[];
  onSelectProject: (projectId: string) => void;
  onNewProject: () => void;
  onRenameProject: (name: string) => void;
}

export function Header({
  activeStep,
  canViewTheater,
  onSelectStep,
  isRunning,
  user,
  currentProjectId,
  currentProjectName,
  savedProjects,
  onSelectProject,
  onNewProject,
  onRenameProject,
}: HeaderProps) {
  const [projectsOpen, setProjectsOpen] = useState(false);
  const [editingName, setEditingName] = useState(false);
  const [draftName, setDraftName] = useState(currentProjectName || "");

  useEffect(() => {
    setDraftName(currentProjectName || "");
    setEditingName(false);
  }, [currentProjectId, currentProjectName]);

  const commitRename = () => {
    setEditingName(false);
    const trimmed = draftName.trim();
    if (trimmed !== (currentProjectName || "").trim()) {
      onRenameProject(trimmed);
    }
  };

  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#09090b]/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-3 px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 to-orange-600 text-zinc-950 shadow-lg shadow-amber-500/20">
            <Clapperboard className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-white">
                Step Through Photos
              </h1>
              <span
                data-testid="app-version-badge"
                className="rounded-md border border-amber-400/25 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-300"
              >
                v{pkg.version}
              </span>
            </div>
            <p className="text-[11px] text-zinc-400">
              Parallel First-to-Last Frame Video Studio
            </p>
          </div>
        </div>

        {/* Center studio stepper */}
        <nav className="hidden items-center gap-1 rounded-full border border-white/10 bg-zinc-900/90 p-1 lg:flex">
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

        {/* Right: Inline Project Name + Saved Projects switcher + Signed-in User */}
        <div className="flex items-center gap-2">
          {currentProjectId && (
            <div className="hidden items-center sm:flex">
              {editingName ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    commitRename();
                  }}
                  className="flex items-center gap-1"
                >
                  <input
                    type="text"
                    autoFocus
                    data-testid="project-name-input"
                    value={draftName}
                    onChange={(e) => setDraftName(e.target.value)}
                    onBlur={commitRename}
                    placeholder="Name this project..."
                    maxLength={80}
                    className="w-40 rounded-lg border border-amber-400 bg-zinc-950 px-2.5 py-1 text-xs text-white focus:outline-none"
                  />
                  <button
                    type="submit"
                    aria-label="Save project name"
                    className="rounded-md bg-amber-500 p-1 text-zinc-950 hover:bg-amber-400"
                  >
                    <Check className="h-3.5 w-3.5" />
                  </button>
                </form>
              ) : (
                <button
                  type="button"
                  data-testid="project-name-btn"
                  onClick={() => setEditingName(true)}
                  title="Click to rename project"
                  className="inline-flex max-w-[170px] items-center gap-1.5 rounded-lg border border-white/10 bg-zinc-900/80 px-2.5 py-1.5 text-xs text-zinc-200 transition hover:border-amber-400/50 hover:text-amber-200"
                >
                  <span className="truncate font-medium">
                    {currentProjectName || `Untitled (${currentProjectId.slice(0, 6)})`}
                  </span>
                  <Pencil className="h-3 w-3 shrink-0 text-zinc-500" />
                </button>
              )}
            </div>
          )}

          {/* Projects dropdown */}
          <div className="relative">
            <button
              type="button"
              data-testid="projects-menu-btn"
              onClick={() => setProjectsOpen((o) => !o)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-white/25 hover:bg-zinc-800"
            >
              <FolderOpen className="h-3.5 w-3.5 text-amber-400" />
              <span className="hidden sm:inline">Projects</span>
              {savedProjects.length > 0 && (
                <span className="rounded bg-zinc-800 px-1.5 py-0.2 font-mono text-[10px] text-zinc-400">
                  {savedProjects.length}
                </span>
              )}
              <ChevronDown className="h-3 w-3 text-zinc-500" />
            </button>

            {projectsOpen && (
              <div
                data-testid="projects-dropdown"
                className="absolute right-0 mt-2 w-72 overflow-hidden rounded-xl border border-white/15 bg-[#121216] shadow-2xl"
              >
                <div className="flex items-center justify-between border-b border-white/10 px-3 py-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                    Saved Sessions
                  </span>
                  <button
                    type="button"
                    data-testid="new-project-btn"
                    onClick={() => {
                      setProjectsOpen(false);
                      onNewProject();
                    }}
                    className="inline-flex items-center gap-1 rounded-md bg-amber-500 px-2 py-1 text-[11px] font-semibold text-zinc-950 hover:bg-amber-400"
                  >
                    <Plus className="h-3 w-3" />
                    New
                  </button>
                </div>
                <div className="max-h-72 overflow-y-auto p-1.5">
                  {savedProjects.length === 0 ? (
                    <p className="p-3 text-center text-xs text-zinc-500">No saved projects yet.</p>
                  ) : (
                    savedProjects.map((item) => {
                      const active = item.id === currentProjectId;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => {
                            setProjectsOpen(false);
                            onSelectProject(item.id);
                          }}
                          className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs transition ${
                            active
                              ? "bg-amber-500/15 text-amber-200"
                              : "text-zinc-300 hover:bg-zinc-800/80"
                          }`}
                        >
                          <div className="min-w-0">
                            <p className="truncate font-medium">
                              {item.name || item.subject_name || `Project ${item.id.slice(0, 6)}`}
                            </p>
                            <p className="font-mono text-[10px] text-zinc-500">
                              {item.photo_count} photos
                              {item.total_scenes > 0
                                ? ` · ${item.ready_scenes}/${item.total_scenes} scenes`
                                : ""}
                            </p>
                          </div>
                          <span
                            className={`ml-2 shrink-0 rounded-full px-2 py-0.5 font-mono text-[9px] uppercase ${
                              item.status === "completed"
                                ? "bg-emerald-500/15 text-emerald-300"
                                : item.status === "failed"
                                ? "bg-red-500/15 text-red-300"
                                : item.status === "draft"
                                ? "bg-zinc-800 text-zinc-400"
                                : "bg-indigo-500/15 text-indigo-300"
                            }`}
                          >
                            {item.status}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Signed-in user identity & Sign Out / Sign In */}
          {user && (
            <div
              data-testid="user-identity-pill"
              className="flex items-center gap-2 rounded-lg border border-white/10 bg-zinc-900/90 px-2.5 py-1.5 text-xs"
            >
              <div className="flex h-5 w-5 items-center justify-center rounded-full bg-indigo-500/20 text-[10px] font-bold uppercase text-indigo-300">
                {user.authenticated ? user.email.charAt(0) : <User className="h-3 w-3" />}
              </div>
              <span
                data-testid="user-email"
                className="hidden max-w-[160px] truncate text-[11px] text-zinc-300 md:inline"
                title={user.email}
              >
                {user.authenticated ? user.email : "Local Dev"}
              </span>
              {user.authenticated && user.logout_url ? (
                <a
                  href={user.logout_url}
                  data-testid="sign-out-link"
                  title="Sign out of IAP session"
                  className="inline-flex items-center gap-1 rounded border border-white/10 bg-zinc-800 px-1.5 py-0.5 text-[10px] font-medium text-zinc-300 transition hover:border-red-400/40 hover:text-red-300"
                >
                  <LogOut className="h-3 w-3" />
                  <span className="hidden sm:inline">Sign out</span>
                </a>
              ) : (
                <span
                  data-testid="auth-mode-badge"
                  className="inline-flex items-center gap-1 rounded border border-white/10 bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-400"
                >
                  <LogIn className="h-3 w-3" />
                  Local
                </span>
              )}
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
