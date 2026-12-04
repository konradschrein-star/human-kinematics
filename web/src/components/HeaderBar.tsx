import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Crosshair,
  ExternalLink,
  Keyboard,
  Monitor,
  MousePointer2,
  SlidersHorizontal,
} from "lucide-react";
import type { BackendHealth } from "../engine/api";
import type { LabTab } from "../engine/types";

interface HeaderBarProps {
  activeTab: LabTab;
  onTabChange: (tab: LabTab) => void;
  backend: BackendHealth;
  onProbeBackend: () => void;
  isProbing: boolean;
  embed?: boolean;
}

const TABS: Array<{
  id: LabTab;
  label: string;
  icon: typeof Crosshair;
}> = [
  { id: "pointer", label: "Pointer Kinematics", icon: Crosshair },
  { id: "keystrokes", label: "Keystroke Dynamics", icon: Keyboard },
  { id: "benchmark", label: "Adversarial Benchmark", icon: BarChart3 },
  { id: "capture", label: "Your Mouse vs. v4", icon: MousePointer2 },
  { id: "sandbox", label: "Build Your Engine", icon: SlidersHorizontal },
];

const DEFAULT_DOCS_URL =
  "https://github.com/human-kinematics/human-kinematics/blob/main/METHODOLOGY.md";

function resolveDocsUrl(): string {
  const configured = import.meta.env.VITE_DOCS_URL as string | undefined;
  if (configured && configured.trim().length > 0) {
    return configured.trim();
  }
  if (
    typeof window !== "undefined" &&
    window.location.hostname.endsWith(".github.io")
  ) {
    const owner = window.location.hostname.replace(/\.github\.io$/, "");
    const repo =
      window.location.pathname.split("/").filter(Boolean)[0] ??
      "human-kinematics";
    if (owner) {
      return `https://github.com/${owner}/${repo}/blob/main/METHODOLOGY.md`;
    }
  }
  return DEFAULT_DOCS_URL;
}

export function HeaderBar({
  activeTab,
  onTabChange,
  backend,
  onProbeBackend,
  isProbing,
  embed = false,
}: HeaderBarProps) {
  const docsUrl = resolveDocsUrl();
  return (
    <header className="sticky top-0 z-30 border-b border-zinc-800 bg-zinc-950/95 backdrop-blur-sm">
      <div className="mx-auto flex min-h-14 max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-1.5 xl:h-14 xl:flex-nowrap xl:py-0">
        {/* Brand Identity */}
        <div className="flex min-w-0 shrink-0 items-center gap-2.5">
          <div className="flex size-7 shrink-0 items-center justify-center rounded-md border border-indigo-500/35 bg-indigo-500/10 text-indigo-400">
            <Activity className="size-4" strokeWidth={1.75} />
          </div>
          <div className="flex min-w-0 items-baseline gap-2">
            <span className="font-mono text-sm font-semibold tracking-tight whitespace-nowrap text-zinc-100">
              human-kinematics
            </span>
            {!embed && (
              <>
                <span className="hidden h-3.5 w-px bg-zinc-800 2xl:inline-block" />
                <span className="hidden truncate text-xs text-zinc-400 2xl:inline">
                  Neuromotor Input Physics Lab
                </span>
              </>
            )}
          </div>
        </div>

        {/* 5-Tab Mode Switcher */}
        <nav
          aria-label="Laboratory modules"
          role="tablist"
          className="order-3 flex max-w-full items-center overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-900 p-0.5 xl:order-2"
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => onTabChange(tab.id)}
                className={`flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors active:scale-[0.98] ${
                  isActive
                    ? "border border-zinc-700/80 bg-zinc-800 text-zinc-100"
                    : "border border-transparent text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Icon
                  className={`size-3.5 shrink-0 ${
                    isActive ? "text-indigo-400" : "text-zinc-500"
                  }`}
                  strokeWidth={1.75}
                />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Engine Status, Version & Docs */}
        <div className="order-2 flex shrink-0 items-center gap-1.5 xl:order-3">
          <button
            type="button"
            onClick={onProbeBackend}
            disabled={isProbing}
            title={
              backend.connected
                ? `Connected to ${backend.endpoint}. Click to re-verify.`
                : `Standalone browser simulation. Click to probe ${backend.endpoint}.`
            }
            className={`flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium whitespace-nowrap transition-colors active:scale-[0.97] ${
              backend.connected
                ? "border-indigo-500/35 bg-indigo-500/10 text-indigo-300 hover:bg-indigo-500/15"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
            }`}
          >
            <span
              className={`size-1.5 rounded-full ${
                backend.connected ? "bg-indigo-400" : "bg-zinc-500"
              }`}
            />
            {backend.connected ? (
              <Cpu className="size-3.5 text-indigo-400" strokeWidth={1.75} />
            ) : (
              <Monitor className="size-3.5 text-zinc-500" strokeWidth={1.75} />
            )}
            <span className="hidden md:inline">
              {isProbing
                ? "Probing API..."
                : backend.connected
                  ? "Live Python API"
                  : "Browser Simulation"}
            </span>
          </button>

          {!embed && (
            <>
              <span className="hidden rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 font-mono text-[11px] whitespace-nowrap text-zinc-400 tabular-nums lg:inline-block">
                v1.0.0 · v1–v4 Core
              </span>

              <a
                href={docsUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] font-medium whitespace-nowrap text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-100"
                title="Scientific Methodology & Documentation"
              >
                <BookOpen className="size-3.5" strokeWidth={1.75} />
                <span className="hidden sm:inline">Docs</span>
                <ExternalLink
                  className="size-3 text-zinc-500"
                  strokeWidth={1.75}
                />
              </a>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
