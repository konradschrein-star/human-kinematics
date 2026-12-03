import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Layers,
  RotateCcw,
  Target,
  Trash2,
} from "lucide-react";
import { BenchmarkLab } from "./components/BenchmarkLab";
import { EngineSandboxLab } from "./components/EngineSandboxLab";
import { FooterStrip } from "./components/FooterStrip";
import { HeaderBar } from "./components/HeaderBar";
import { HumanCaptureLab } from "./components/HumanCaptureLab";
import { KeystrokeLab } from "./components/KeystrokeLab";
import {
  PointerStage,
  type StageLayerOptions,
} from "./components/PointerStage";
import { TelemetryPanel } from "./components/TelemetryPanel";
import {
  fetchOrSimulateReachBundle,
  probeBackendHealth,
  type BackendHealth,
} from "./engine/api";
import {
  createFittsRingTargets,
  loadOptionalGoldenSamples,
  simulateAllModels,
} from "./engine/kinematics";
import type {
  LabTab,
  ModelId,
  Point2D,
  PollingRateHz,
  ReachBundle,
  SimulatedReach,
  ViewMode,
} from "./engine/types";
import { DEFAULT_TARGET_WIDTH, MODEL_SPECS } from "./engine/types";

const INITIAL_START: Point2D = { x: 136, y: 356 };
const INITIAL_TARGET: Point2D = { x: 688, y: 146 };
const INITIAL_SEED = 4242;

const POLLING_RATES: PollingRateHz[] = [125, 500, 1000];

const MODEL_VIEW_PILLS: Array<{ id: ViewMode; label: string; dotClass?: string }> = [
  {
    id: "sigma-lognormal",
    label: "Sigma-Lognormal (Human v4)",
    dotClass: "bg-indigo-400",
  },
  {
    id: "windmouse",
    label: "WindMouse (Naive)",
    dotClass: "bg-amber-500/80",
  },
  {
    id: "linear",
    label: "Linear Robot",
    dotClass: "bg-zinc-500",
  },
  {
    id: "overlay",
    label: "Overlay All 3",
  },
];

function computeMaxBundleDuration(
  bundle: ReachBundle,
  viewMode: ViewMode
): number {
  if (viewMode === "overlay") {
    return Math.max(
      bundle["sigma-lognormal"].metrics.durationMs,
      bundle.windmouse.metrics.durationMs,
      bundle.linear.metrics.durationMs
    );
  }
  return bundle[viewMode].metrics.durationMs;
}

const VALID_TABS: ReadonlySet<LabTab> = new Set([
  "pointer",
  "keystrokes",
  "benchmark",
  "capture",
  "sandbox",
]);

function readUrlEmbedConfig(): { isEmbed: boolean; initialTab: LabTab } {
  if (typeof window === "undefined") {
    return { isEmbed: false, initialTab: "pointer" };
  }
  const params = new URLSearchParams(window.location.search);
  const embedParam = params.get("embed");
  const isEmbed = embedParam === "1" || embedParam === "true";
  const tabParam = params.get("tab") as LabTab | null;
  const initialTab: LabTab =
    tabParam && VALID_TABS.has(tabParam) ? tabParam : "pointer";
  return { isEmbed, initialTab };
}

export function App() {
  const { isEmbed, initialTab } = readUrlEmbedConfig();
  const [activeTab, setActiveTab] = useState<LabTab>(initialTab);
  const [backend, setBackend] = useState<BackendHealth>({
    connected: false,
    engineLabel: "Browser Simulation",
    endpoint: "http://127.0.0.1:8780/api",
  });
  const [isProbing, setIsProbing] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>("overlay");
  const [inspectedModel, setInspectedModel] =
    useState<ModelId>("sigma-lognormal");
  const [pollingRateHz, setPollingRateHz] = useState<PollingRateHz>(500);
  const [seed, setSeed] = useState<number>(INITIAL_SEED);
  const [layers, setLayers] = useState<StageLayerOptions>({
    showSpeedHeat: true,
    showVelocityDots: true,
    showCurvatureChord: true,
    showCoalescing: true,
    showLandingZoom: true,
  });

  // Initial showcase bundle (optionally hydrated from golden-samples.json if present)
  const [bundle, setBundle] = useState<ReachBundle>(() => {
    const base = simulateAllModels(
      INITIAL_START,
      INITIAL_TARGET,
      DEFAULT_TARGET_WIDTH,
      500,
      INITIAL_SEED
    );
    const golden = loadOptionalGoldenSamples();
    if (golden?.reaches) {
      return {
        "sigma-lognormal":
          golden.reaches["sigma-lognormal"] ?? base["sigma-lognormal"],
        windmouse: golden.reaches.windmouse ?? base.windmouse,
        linear: golden.reaches.linear ?? base.linear,
      };
    }
    return base;
  });

  const [ghostTrails, setGhostTrails] = useState<SimulatedReach[]>([]);
  const maxDurationMs = useMemo(
    () => computeMaxBundleDuration(bundle, viewMode),
    [bundle, viewMode]
  );
  const [playheadMs, setPlayheadMs] = useState<number>(() =>
    computeMaxBundleDuration(bundle, "overlay")
  );
  const [isPlaying, setIsPlaying] = useState(false);

  // ISO 9241-9 Fitts 8-Target Ring state
  const ringGeometry = useMemo(() => createFittsRingTargets(), []);
  const [fittsRingActive, setFittsRingActive] = useState(false);
  const [fittsRingStep, setFittsRingStep] = useState(0);

  const rafRef = useRef<number | null>(null);
  const ringTimerRef = useRef<number | null>(null);

  const runHealthProbe = useCallback(async (showSpinner = true): Promise<void> => {
    if (showSpinner) setIsProbing(true);
    try {
      const result = await probeBackendHealth();
      setBackend(result);
    } finally {
      if (showSpinner) setIsProbing(false);
    }
  }, []);

  useEffect(() => {
    if (import.meta.env.MODE === "test") return;
    void runHealthProbe(false);
  }, [runHealthProbe]);

  const stopAnimations = useCallback((): void => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (ringTimerRef.current !== null) {
      window.clearTimeout(ringTimerRef.current);
      ringTimerRef.current = null;
    }
  }, []);

  const dispatchReach = useCallback(
    async (
      from: Point2D,
      to: Point2D,
      opts: {
        nextSeed: number;
        nextHz?: PollingRateHz;
        keepGhost?: boolean;
        autoPlay?: boolean;
      }
    ): Promise<void> => {
      const hz = opts.nextHz ?? pollingRateHz;
      if (opts.keepGhost) {
        const primaryKey: ModelId =
          viewMode === "overlay" ? "sigma-lognormal" : viewMode;
        setGhostTrails((prev) => [bundle[primaryKey], ...prev].slice(0, 10));
      }

      const { bundle: nextBundle } = await fetchOrSimulateReachBundle(from, to, {
        targetWidthPx: DEFAULT_TARGET_WIDTH,
        pollingRateHz: hz,
        seed: opts.nextSeed,
        useLiveApi: backend.connected,
      });

      setBundle(nextBundle);
      const nextMax = computeMaxBundleDuration(nextBundle, viewMode);
      if (opts.autoPlay ?? true) {
        setPlayheadMs(0);
        setIsPlaying(true);
      } else {
        setPlayheadMs(nextMax);
        setIsPlaying(false);
      }
    },
    [backend.connected, bundle, pollingRateHz, viewMode]
  );

  // Playback animation loop
  useEffect(() => {
    if (!isPlaying) return undefined;
    const startWall = performance.now() - playheadMs;

    const frame = (now: number): void => {
      const elapsed = now - startWall;
      if (elapsed >= maxDurationMs) {
        setPlayheadMs(maxDurationMs);
        setIsPlaying(false);
        rafRef.current = null;
      } else {
        setPlayheadMs(elapsed);
        rafRef.current = window.requestAnimationFrame(frame);
      }
    };

    rafRef.current = window.requestAnimationFrame(frame);
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlaying, maxDurationMs]);

  // Auto-advance Fitts 8-Target Ring when current reach finishes
  useEffect(() => {
    if (!fittsRingActive || isPlaying) return undefined;
    const totalSteps = ringGeometry.sequence.length - 1;
    if (fittsRingStep >= totalSteps) {
      setFittsRingActive(false);
      return undefined;
    }

    ringTimerRef.current = window.setTimeout(() => {
      const nextStep = fittsRingStep + 1;
      if (nextStep >= totalSteps) {
        setFittsRingActive(false);
        return;
      }
      const fromPt = ringGeometry.targets[ringGeometry.sequence[nextStep]];
      const toPt = ringGeometry.targets[ringGeometry.sequence[nextStep + 1]];
      const nextSeed = seed + 53 + nextStep * 17;
      setSeed(nextSeed);
      setFittsRingStep(nextStep);
      void dispatchReach(fromPt, toPt, {
        nextSeed,
        keepGhost: true,
        autoPlay: true,
      });
    }, 180);

    return () => {
      if (ringTimerRef.current !== null) {
        window.clearTimeout(ringTimerRef.current);
        ringTimerRef.current = null;
      }
    };
  }, [dispatchReach, fittsRingActive, fittsRingStep, isPlaying, ringGeometry, seed]);

  const handleStageTargetClick = (nextTarget: Point2D): void => {
    stopAnimations();
    setFittsRingActive(false);
    const currentOrigin = bundle["sigma-lognormal"].target;
    const nextSeed = seed + 29;
    setSeed(nextSeed);
    void dispatchReach(currentOrigin, nextTarget, {
      nextSeed,
      keepGhost: true,
      autoPlay: true,
    });
  };

  const handleSelectViewMode = (mode: ViewMode): void => {
    setViewMode(mode);
    if (mode !== "overlay") {
      setInspectedModel(mode);
    }
    const nextMax = computeMaxBundleDuration(bundle, mode);
    setPlayheadMs(nextMax);
    setIsPlaying(false);
  };

  const handlePollingRateChange = (hz: PollingRateHz): void => {
    setPollingRateHz(hz);
    const { start, target } = bundle["sigma-lognormal"];
    void dispatchReach(start, target, {
      nextSeed: seed,
      nextHz: hz,
      keepGhost: false,
      autoPlay: false,
    });
  };

  const handleCompareAll3 = (): void => {
    stopAnimations();
    setFittsRingActive(false);
    setViewMode("overlay");
    setInspectedModel("sigma-lognormal");
    setGhostTrails([]);
    const nextSeed = seed + 41;
    setSeed(nextSeed);
    void dispatchReach(INITIAL_START, INITIAL_TARGET, {
      nextSeed,
      keepGhost: false,
      autoPlay: true,
    });
  };

  const handleStartFittsRing = (): void => {
    stopAnimations();
    setGhostTrails([]);
    if (viewMode === "overlay") {
      setViewMode("sigma-lognormal");
      setInspectedModel("sigma-lognormal");
    }
    const fromPt = ringGeometry.targets[ringGeometry.sequence[0]];
    const toPt = ringGeometry.targets[ringGeometry.sequence[1]];
    const nextSeed = seed + 71;
    setSeed(nextSeed);
    setFittsRingStep(0);
    setFittsRingActive(true);
    void dispatchReach(fromPt, toPt, {
      nextSeed,
      keepGhost: false,
      autoPlay: true,
    });
  };

  const handleReplay = (): void => {
    stopAnimations();
    setPlayheadMs(0);
    setIsPlaying(true);
  };

  const handleClear = (): void => {
    stopAnimations();
    setFittsRingActive(false);
    setGhostTrails([]);
    const nextSeed = INITIAL_SEED;
    setSeed(nextSeed);
    const resetBundle = simulateAllModels(
      INITIAL_START,
      INITIAL_TARGET,
      DEFAULT_TARGET_WIDTH,
      pollingRateHz,
      nextSeed
    );
    setBundle(resetBundle);
    setPlayheadMs(computeMaxBundleDuration(resetBundle, viewMode));
    setIsPlaying(false);
  };

  const handleNewSeed = (): void => {
    stopAnimations();
    setFittsRingActive(false);
    const { start, target } = bundle["sigma-lognormal"];
    const nextSeed = seed + 131;
    setSeed(nextSeed);
    void dispatchReach(start, target, {
      nextSeed,
      keepGhost: false,
      autoPlay: true,
    });
  };

  const handleToggleLayer = (key: keyof StageLayerOptions): void => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const activeRingTargetIdx =
    ringGeometry.sequence[
      Math.min(fittsRingStep + 1, ringGeometry.sequence.length - 1)
    ];

  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100">
      <HeaderBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        backend={backend}
        onProbeBackend={() => void runHealthProbe()}
        isProbing={isProbing}
        embed={isEmbed}
      />

      <main className="mx-auto flex w-full max-w-[1440px] flex-1 flex-col gap-3.5 px-4 py-4">
        {activeTab === "pointer" && (
          <>
            {/* Compact Precision Control Strip */}
            <section
              aria-label="Trajectory model and hardware controls"
              className="flex flex-wrap items-center justify-between gap-2.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2"
            >
              {/* Model Selector Pills */}
              <div className="flex flex-wrap items-center gap-1">
                {MODEL_VIEW_PILLS.map((pill) => {
                  const selected = viewMode === pill.id;
                  return (
                    <button
                      key={pill.id}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleSelectViewMode(pill.id)}
                      title={
                        pill.id === "overlay"
                          ? "Overlay Sigma-Lognormal v4, WindMouse, and Linear Robot simultaneously"
                          : MODEL_SPECS[pill.id].description
                      }
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors active:scale-[0.97] ${
                        selected
                          ? pill.id === "sigma-lognormal" || pill.id === "overlay"
                            ? "border-indigo-500/40 bg-indigo-500/12 text-indigo-200"
                            : pill.id === "windmouse"
                              ? "border-amber-500/35 bg-amber-500/10 text-amber-200"
                              : "border-zinc-700 bg-zinc-800 text-zinc-100"
                          : "border-transparent bg-zinc-950/60 text-zinc-400 hover:border-zinc-800 hover:text-zinc-200"
                      }`}
                    >
                      {pill.dotClass && (
                        <span
                          className={`size-1.5 rounded-full ${pill.dotClass}`}
                        />
                      )}
                      <span>{pill.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Hardware HID Polling Rate Segmented Toggle */}
                <div
                  role="group"
                  aria-label="Hardware HID polling rate"
                  className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5"
                >
                  {POLLING_RATES.map((hz) => (
                    <button
                      key={hz}
                      type="button"
                      aria-pressed={pollingRateHz === hz}
                      onClick={() => handlePollingRateChange(hz)}
                      className={`rounded px-2 py-1 font-mono text-[11px] tabular-nums transition-colors ${
                        pollingRateHz === hz
                          ? "bg-zinc-800 text-zinc-100"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      {hz.toLocaleString()} Hz
                    </button>
                  ))}
                </div>

                {/* One-Click Demo Actions */}
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleCompareAll3}
                    className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/50 bg-indigo-500 px-2.5 py-1 text-xs font-semibold text-white transition-colors hover:bg-indigo-400 active:scale-[0.96]"
                  >
                    <Layers className="size-3.5" strokeWidth={1.75} />
                    <span>Compare All 3</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleStartFittsRing}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors active:scale-[0.96] ${
                      fittsRingActive
                        ? "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                        : "border-zinc-800 bg-zinc-950 text-zinc-200 hover:border-zinc-700 hover:bg-zinc-800"
                    }`}
                  >
                    <Target className="size-3.5 text-indigo-400" strokeWidth={1.75} />
                    <span>Fitts 8-Target Ring</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleReplay}
                    className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.96]"
                  >
                    <RotateCcw className="size-3.5" strokeWidth={1.75} />
                    <span>Replay</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleClear}
                    className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-200 active:scale-[0.96]"
                  >
                    <Trash2 className="size-3.5" strokeWidth={1.75} />
                    <span>Clear</span>
                  </button>
                </div>
              </div>
            </section>

            {/* Hero 65% Stage / 35% Live Telemetry Split */}
            <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
              <div className="lg:col-span-8">
                <PointerStage
                  bundle={bundle}
                  ghostTrails={ghostTrails}
                  viewMode={viewMode}
                  inspectedModel={inspectedModel}
                  layers={layers}
                  onToggleLayer={handleToggleLayer}
                  playheadMs={playheadMs}
                  maxDurationMs={maxDurationMs}
                  isPlaying={isPlaying}
                  onScrubPlayhead={(ms) => {
                    setIsPlaying(false);
                    setPlayheadMs(ms);
                  }}
                  onDispatchTarget={handleStageTargetClick}
                  onReplay={handleReplay}
                  onNewSeed={handleNewSeed}
                  fittsRing={{
                    active: fittsRingActive,
                    targets: ringGeometry.targets,
                    activeTargetIdx: activeRingTargetIdx,
                    stepNumber: fittsRingStep + 1,
                    totalSteps: ringGeometry.sequence.length - 1,
                  }}
                />
              </div>

              <div className="lg:col-span-4">
                <TelemetryPanel
                  bundle={bundle}
                  viewMode={viewMode}
                  inspectedModel={inspectedModel}
                  onSelectInspectedModel={setInspectedModel}
                  playheadMs={playheadMs}
                />
              </div>
            </div>
          </>
        )}

        {activeTab === "keystrokes" && (
          <KeystrokeLab useLiveApi={backend.connected} />
        )}

        {activeTab === "benchmark" && (
          <BenchmarkLab
            useLiveApi={backend.connected}
            pollingRateHz={pollingRateHz}
            onChangePollingRate={handlePollingRateChange}
          />
        )}

        {activeTab === "capture" && <HumanCaptureLab />}

        {activeTab === "sandbox" && <EngineSandboxLab />}
      </main>

      {!isEmbed && <FooterStrip />}
    </div>
  );
}

export default App;
