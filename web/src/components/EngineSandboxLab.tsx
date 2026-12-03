import { useMemo, useRef, useState } from "react";
import {
  Activity,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Crosshair,
  Flame,
  ShieldAlert,
  ShieldCheck,
  Shuffle,
  SlidersHorizontal,
  XCircle,
} from "lucide-react";
import {
  generateCustomEnginePython,
  generateCustomEngineTypeScript,
} from "../engine/codegen";
import {
  buildSpeedHeatSegments,
  computeHumanLikenessScore,
  deriveLognormalMu,
  ENGINE_PRESETS,
  simulateCustomKinematics,
  VELOCITY_HEAT_GRADIENT_CSS,
} from "../engine/kinematics";
import type {
  CustomEngineParams,
  EnginePresetId,
  Point2D,
  PollingRateHz,
  TrajectorySample,
} from "../engine/types";
import {
  DEFAULT_TARGET_WIDTH,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "../engine/types";

const SANDBOX_START: Point2D = { x: 132, y: 350 };
const SANDBOX_INITIAL_TARGET: Point2D = { x: 696, y: 148 };
const SANDBOX_POLLING_RATES: PollingRateHz[] = [60, 125, 500, 1000];

const DEFAULT_PRESET =
  ENGINE_PRESETS.find((p) => p.id === "balanced-v4") ?? ENGINE_PRESETS[0];

const CHART_W = 380;
const CHART_H = 166;
const PAD_L = 40;
const PAD_R = 14;
const PAD_T = 22;
const PAD_B = 26;
const PLOT_W = CHART_W - PAD_L - PAD_R;
const PLOT_H = CHART_H - PAD_T - PAD_B;

function buildVelocityChartPaths(
  samples: TrajectorySample[],
  durationMs: number,
  maxSpeed: number
): { linePath: string; areaPath: string } {
  if (samples.length < 2 || maxSpeed <= 0) return { linePath: "", areaPath: "" };
  const dur = Math.max(1, durationMs);
  const step = Math.max(1, Math.floor(samples.length / 130));
  const coords: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < samples.length; i += step) {
    const s = samples[i];
    const u = Math.min(1, Math.max(0, s.t / dur));
    coords.push({
      x: PAD_L + u * PLOT_W,
      y: PAD_T + PLOT_H - (Math.min(s.speed, maxSpeed) / maxSpeed) * PLOT_H,
    });
  }
  const last = samples[samples.length - 1];
  coords.push({
    x: PAD_L + Math.min(1, Math.max(0, last.t / dur)) * PLOT_W,
    y: PAD_T + PLOT_H - (Math.min(last.speed, maxSpeed) / maxSpeed) * PLOT_H,
  });
  const linePath = coords
    .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
    .join(" ");
  const baselineY = (PAD_T + PLOT_H).toFixed(1);
  const areaPath = `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${baselineY} L${coords[0].x.toFixed(1)},${baselineY} Z`;
  return { linePath, areaPath };
}

function buildPolylinePath(samples: TrajectorySample[], maxPoints = 220): string {
  if (samples.length < 2) return "";
  const step = Math.max(1, Math.floor((samples.length - 1) / maxPoints));
  const parts: string[] = [];
  for (let i = 0; i < samples.length - 1; i += step) {
    parts.push(
      `${i === 0 ? "M" : "L"}${samples[i].x.toFixed(1)},${samples[i].y.toFixed(1)}`
    );
  }
  const last = samples[samples.length - 1];
  parts.push(`L${last.x.toFixed(1)},${last.y.toFixed(1)}`);
  return parts.join(" ");
}

export function EngineSandboxLab() {
  const [params, setParams] = useState<CustomEngineParams>(() => ({
    ...DEFAULT_PRESET.params,
  }));
  const [activePreset, setActivePreset] = useState<EnginePresetId | "custom">(
    DEFAULT_PRESET.id
  );
  const [target, setTarget] = useState<Point2D>(SANDBOX_INITIAL_TARGET);
  const [seed, setSeed] = useState<number>(4242);
  const [showSpeedHeat, setShowSpeedHeat] = useState(true);
  const [codeLang, setCodeLang] = useState<"python" | "typescript">("python");
  const [copied, setCopied] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);

  const reach = useMemo(
    () =>
      simulateCustomKinematics(
        SANDBOX_START,
        target,
        params,
        DEFAULT_TARGET_WIDTH,
        seed
      ),
    [params, seed, target]
  );

  const m = reach.metrics;
  const score = useMemo(() => computeHumanLikenessScore(m), [m]);
  const derivedMu = useMemo(
    () => deriveLognormalMu(params.peakTimingBias, params.sigma),
    [params.peakTimingBias, params.sigma]
  );

  const heatSegments = useMemo(() => {
    if (!showSpeedHeat) return [];
    return buildSpeedHeatSegments(
      reach.samples,
      m.durationMs + 1,
      m.peakSpeedPxPerSec,
      155
    );
  }, [m.durationMs, m.peakSpeedPxPerSec, reach.samples, showSpeedHeat]);

  const codeSnippet = useMemo(
    () =>
      codeLang === "python"
        ? generateCustomEnginePython(params)
        : generateCustomEngineTypeScript(params),
    [codeLang, params]
  );

  const updateParam = <K extends keyof CustomEngineParams>(
    key: K,
    value: CustomEngineParams[K]
  ): void => {
    setParams((prev) => ({ ...prev, [key]: value }));
    setActivePreset("custom");
    setCopied(false);
  };

  const applyPreset = (presetId: EnginePresetId): void => {
    const found = ENGINE_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setParams({ ...found.params });
    setActivePreset(found.id);
    setCopied(false);
  };

  const handleStageClick = (e: React.MouseEvent<SVGSVGElement>): void => {
    const el = svgRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.round(
      Math.min(
        STAGE_WIDTH - 28,
        Math.max(28, ((e.clientX - rect.left) / rect.width) * STAGE_WIDTH)
      )
    );
    const y = Math.round(
      Math.min(
        STAGE_HEIGHT - 28,
        Math.max(28, ((e.clientY - rect.top) / rect.height) * STAGE_HEIGHT)
      )
    );
    if (Math.hypot(x - SANDBOX_START.x, y - SANDBOX_START.y) < 60) return;
    setTarget({ x, y });
  };

  const handleCopyCode = async (): Promise<void> => {
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(codeSnippet);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const gridLines = useMemo(() => {
    const minorX: number[] = [];
    const majorX: number[] = [];
    for (let x = 20; x < STAGE_WIDTH; x += 20) {
      if (x % 100 === 0) majorX.push(x);
      else minorX.push(x);
    }
    const minorY: number[] = [];
    const majorY: number[] = [];
    for (let y = 20; y < STAGE_HEIGHT; y += 20) {
      if (y % 100 === 0) majorY.push(y);
      else minorY.push(y);
    }
    return { minorX, majorX, minorY, majorY };
  }, []);

  const maxSpeed = Math.max(
    400,
    Math.ceil(Math.max(400, m.peakSpeedPxPerSec) / 250) * 250
  );
  const { linePath, areaPath } = useMemo(
    () => buildVelocityChartPaths(reach.samples, m.durationMs, maxSpeed),
    [m.durationMs, maxSpeed, reach.samples]
  );

  const bandX0 = PAD_L + 0.28 * PLOT_W;
  const bandX1 = PAD_L + 0.5 * PLOT_W;
  const tPeakX = PAD_L + m.tPeak * PLOT_W;
  const tPeakY =
    PAD_T + PLOT_H - (Math.min(m.peakSpeedPxPerSec, maxSpeed) / maxSpeed) * PLOT_H;

  const detectorRows = [
    {
      key: "asymmetricBell",
      label: "Asymmetric Bell",
      detail: `t_peak ${m.tPeak.toFixed(2)}`,
      passed: m.detectorChecks.asymmetricBell,
    },
    {
      key: "twoThirdsPowerLaw",
      label: "2/3 Power Law",
      detail: `r ${m.powerLawCorr.toFixed(2)}`,
      passed: m.detectorChecks.twoThirdsPowerLaw,
    },
    {
      key: "curvatureBand",
      label: "Curvature Band",
      detail: `${m.lateralBowPct.toFixed(1)}% bow`,
      passed: m.detectorChecks.curvatureBand,
    },
    {
      key: "coalescedSubSamples",
      label: "Coalesced Sub-Samples",
      detail: `${m.samplesPerFrame.toFixed(1)}/fr`,
      passed: m.detectorChecks.coalescedSubSamples,
    },
    {
      key: "nonLinearVariance",
      label: "Non-Linear Variance",
      detail: `CV ${m.velocityCv.toFixed(2)}`,
      passed: m.detectorChecks.nonLinearVariance,
    },
  ];

  const verdictStyle =
    m.botRiskVerdict === "Human-Like"
      ? "border-indigo-500/35 bg-indigo-500/12 text-indigo-300"
      : m.botRiskVerdict === "Borderline"
        ? "border-amber-500/30 bg-amber-500/10 text-amber-300/90"
        : "border-zinc-700 bg-zinc-800/80 text-zinc-400";

  // Frame-boundary markers for coalescing inspection
  const frameBoundaryPoints = useMemo(
    () => reach.samples.filter((s) => !s.isCoalescedSubsample),
    [reach.samples]
  );

  return (
    <div className="flex flex-col gap-3.5">
      {/* Top Preset Bar */}
      <section
        aria-label="Custom kinematics engine presets"
        className="flex flex-wrap items-center justify-between gap-2.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3.5 py-2.5"
      >
        <div className="flex items-center gap-2">
          <SlidersHorizontal
            className="size-4 text-indigo-400"
            strokeWidth={1.75}
          />
          <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
            Build Your Engine
          </h1>
          <span className="hidden h-3.5 w-px bg-zinc-800 sm:inline-block" />
          <span className="hidden text-xs text-zinc-400 sm:inline">
            Parametric Neuromotor Sandbox
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {ENGINE_PRESETS.map((preset) => {
            const selected = activePreset === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={selected}
                title={preset.description}
                onClick={() => applyPreset(preset.id)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors active:scale-[0.97] ${
                  selected
                    ? "border-indigo-500/40 bg-indigo-500/12 text-indigo-200"
                    : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
                }`}
              >
                {preset.label}
              </button>
            );
          })}

          <button
            type="button"
            onClick={() => setSeed((s) => s + 137)}
            title="Resample stochastic trial seed"
            className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.97]"
          >
            <Shuffle className="size-3.5" strokeWidth={1.75} />
            <span>Reseed</span>
          </button>
        </div>
      </section>

      {/* Main Split: 4-col Parametric Sliders + 8-col Live Stage, Velocity & Detector */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
        {/* Left: Parametric Physics Controls */}
        <section
          aria-label="Kinematic physics parameters"
          className="flex flex-col gap-3 rounded-lg border border-zinc-800 bg-zinc-900 p-3.5 lg:col-span-4"
        >
          <div className="flex items-center justify-between border-b border-zinc-800 pb-2">
            <span className="text-xs font-semibold tracking-tight text-zinc-100">
              Parametric Physics Controls
            </span>
            <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
              {activePreset === "custom" ? "Custom Tuning" : activePreset}
            </span>
          </div>

          <SliderRow
            id="slider-sigma"
            label="Lognormal Skew (sigma)"
            valueDisplay={params.sigma.toFixed(2)}
            hint="human 0.22–0.34"
            min={0.12}
            max={0.65}
            step={0.01}
            value={params.sigma}
            onChange={(v) => updateParam("sigma", v)}
          />

          <SliderRow
            id="slider-peak-timing"
            label="Peak Timing Bias (mu / asymmetry)"
            valueDisplay={`${params.peakTimingBias.toFixed(2)} (mu ${derivedMu.toFixed(2)})`}
            hint="human t_peak 0.28–0.50"
            min={0.18}
            max={0.78}
            step={0.01}
            value={params.peakTimingBias}
            onChange={(v) => updateParam("peakTimingBias", v)}
          />

          <SliderRow
            id="slider-lateral-bow"
            label="Lateral Bow (%)"
            valueDisplay={`${params.lateralBowPct.toFixed(1)}%`}
            hint="human 1.8–16.5%"
            min={0}
            max={22}
            step={0.2}
            value={params.lateralBowPct}
            onChange={(v) => updateParam("lateralBowPct", v)}
          />

          <SliderRow
            id="slider-power-law"
            label="Curvature Braking (2/3 Power Law)"
            valueDisplay={`beta ${params.powerLawExponent.toFixed(2)}`}
            hint="Lacquaniti ideal 0.33"
            min={0}
            max={0.65}
            step={0.01}
            value={params.powerLawExponent}
            onChange={(v) => updateParam("powerLawExponent", v)}
          />

          <SliderRow
            id="slider-corrective"
            label="Meyer Overshoot / Corrective Rate"
            valueDisplay={`${Math.round(params.correctiveRate * 100)}%`}
            hint="submovement weight"
            min={0}
            max={1}
            step={0.05}
            value={params.correctiveRate}
            onChange={(v) => updateParam("correctiveRate", v)}
          />

          <SliderRow
            id="slider-tremor"
            label="8–12 Hz Tremor Amplitude (px)"
            valueDisplay={`${params.tremorAmpPx.toFixed(2)} px`}
            hint="human 0.20–0.85 px"
            min={0}
            max={1.6}
            step={0.02}
            value={params.tremorAmpPx}
            onChange={(v) => updateParam("tremorAmpPx", v)}
          />

          {/* HID Polling Rate Selector */}
          <div className="flex flex-col gap-1.5 border-t border-zinc-800 pt-2.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-zinc-200">HID Polling Rate</span>
              <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
                {m.samplesPerFrame.toFixed(1)} samples / 60Hz frame
              </span>
            </div>
            <div
              role="group"
              aria-label="Sandbox HID polling rate"
              className="grid grid-cols-4 gap-1 rounded-md border border-zinc-800 bg-zinc-950 p-0.5"
            >
              {SANDBOX_POLLING_RATES.map((hz) => {
                const selected = params.pollingRateHz === hz;
                return (
                  <button
                    key={hz}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => updateParam("pollingRateHz", hz)}
                    className={`rounded py-1 font-mono text-[11px] tabular-nums transition-colors ${
                      selected
                        ? "bg-zinc-800 text-zinc-100"
                        : "text-zinc-500 hover:text-zinc-300"
                    }`}
                  >
                    {hz.toLocaleString()} Hz
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Right: Live Stage + Velocity Bell + 5/5 Detector Readiness */}
        <div className="flex flex-col gap-3.5 lg:col-span-8">
          {/* Live Stage Preview */}
          <section className="flex flex-col overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2">
              <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-400 tabular-nums">
                <Crosshair
                  className="size-3.5 text-indigo-400"
                  strokeWidth={1.75}
                />
                <span>
                  ({SANDBOX_START.x}, {SANDBOX_START.y}) → ({target.x},{" "}
                  {target.y})
                </span>
                <span className="text-zinc-600">·</span>
                <span className="text-zinc-300">
                  {Math.round(m.distancePx)} px
                </span>
                <span className="text-zinc-600">·</span>
                <span>MT {Math.round(m.durationMs)} ms</span>
              </div>

              <button
                type="button"
                aria-pressed={showSpeedHeat}
                onClick={() => setShowSpeedHeat((v) => !v)}
                className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  showSpeedHeat
                    ? "border-indigo-500/35 bg-indigo-500/12 text-indigo-200"
                    : "border-zinc-800 bg-zinc-950 text-zinc-500 hover:text-zinc-300"
                }`}
              >
                <Flame className="size-3" strokeWidth={1.75} />
                <span>Speed Heat</span>
              </button>
            </div>

            <div className="bg-zinc-950 select-none">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${STAGE_WIDTH} ${STAGE_HEIGHT}`}
                onClick={handleStageClick}
                className="block aspect-[840/430] max-h-[340px] w-full cursor-crosshair"
                role="application"
                aria-label="Live custom kinematics engine stage preview. Click anywhere to move the target."
              >
                <g stroke="#141418" strokeWidth="0.75">
                  {gridLines.minorX.map((x) => (
                    <line key={`smx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
                  ))}
                  {gridLines.minorY.map((y) => (
                    <line key={`smy-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
                  ))}
                </g>
                <g stroke="#202026" strokeWidth="1">
                  {gridLines.majorX.map((x) => (
                    <line key={`sjx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
                  ))}
                  {gridLines.majorY.map((y) => (
                    <line key={`sjy-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
                  ))}
                </g>

                {/* Straight Reference Chord */}
                <line
                  x1={SANDBOX_START.x}
                  y1={SANDBOX_START.y}
                  x2={target.x}
                  y2={target.y}
                  stroke="#3f3f46"
                  strokeDasharray="4 4"
                  strokeWidth="1"
                />

                {/* Bow Deviation Callout */}
                {m.lateralBowPct >= 0.5 && (
                  <g>
                    <line
                      x1={m.bowChordPoint.x}
                      y1={m.bowChordPoint.y}
                      x2={m.bowPoint.x}
                      y2={m.bowPoint.y}
                      stroke="#818cf8"
                      strokeOpacity="0.65"
                      strokeDasharray="2 2"
                    />
                    <circle cx={m.bowPoint.x} cy={m.bowPoint.y} r="2.5" fill="#818cf8" />
                  </g>
                )}

                {/* Custom Trajectory Path */}
                {showSpeedHeat && heatSegments.length > 0 ? (
                  <g data-testid="sandbox-speed-heat-trail">
                    {heatSegments.map((seg, idx) => (
                      <line
                        key={`sseg-${idx}`}
                        x1={seg.x1.toFixed(1)}
                        y1={seg.y1.toFixed(1)}
                        x2={seg.x2.toFixed(1)}
                        y2={seg.y2.toFixed(1)}
                        stroke={seg.color}
                        strokeWidth={2.6}
                        strokeLinecap="round"
                      />
                    ))}
                  </g>
                ) : (
                  <path
                    d={buildPolylinePath(reach.samples, 240)}
                    fill="none"
                    stroke="#818cf8"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}

                {/* 60 Hz Browser Frame Boundary Markers */}
                {frameBoundaryPoints.map((pt, idx) => (
                  <circle
                    key={`sfb-${idx}`}
                    cx={pt.x}
                    cy={pt.y}
                    r="2.6"
                    fill="#09090b"
                    stroke="#a5b4fc"
                    strokeWidth="1.1"
                  />
                ))}

                {/* Origin */}
                <g transform={`translate(${SANDBOX_START.x}, ${SANDBOX_START.y})`}>
                  <circle r="5" fill="#09090b" stroke="#71717a" strokeWidth="1.4" />
                  <text
                    x="9"
                    y="-8"
                    className="fill-zinc-500 font-mono text-[9.5px]"
                  >
                    ORIGIN
                  </text>
                </g>

                {/* Target */}
                <g transform={`translate(${target.x}, ${target.y})`}>
                  <circle
                    r={DEFAULT_TARGET_WIDTH / 2}
                    fill="rgba(99, 102, 241, 0.08)"
                    stroke="#6366f1"
                    strokeOpacity="0.65"
                    strokeDasharray="3 3"
                    strokeWidth="1.25"
                  />
                  <circle r="2.2" fill="#e4e4e7" />
                  <text
                    x={DEFAULT_TARGET_WIDTH / 2 + 6}
                    y="-6"
                    className="fill-zinc-300 font-mono text-[9.5px] tabular-nums"
                  >
                    TARGET · W={DEFAULT_TARGET_WIDTH}px
                  </text>
                </g>
              </svg>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-900/70 px-3.5 py-2 text-[11px] text-zinc-400">
              {showSpeedHeat ? (
                <div
                  data-testid="sandbox-speed-heat-legend"
                  className="inline-flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-400 tabular-nums"
                >
                  <span className="text-zinc-500">v(t)</span>
                  <span>0</span>
                  <span
                    className="h-1.5 w-16 rounded-full sm:w-20"
                    style={{ background: VELOCITY_HEAT_GRADIENT_CSS }}
                    aria-hidden="true"
                  />
                  <span className="text-zinc-200">
                    {Math.round(m.peakSpeedPxPerSec).toLocaleString()} px/s
                  </span>
                </div>
              ) : (
                <span className="text-zinc-500">
                  Click anywhere on grid to reposition target vector
                </span>
              )}

              <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
                {params.pollingRateHz.toLocaleString()} Hz · {m.sampleCount} samples · bow{" "}
                {m.lateralBowPct.toFixed(1)}% · ratio {m.pathRatio.toFixed(3)}x
              </span>
            </div>
          </section>

          {/* Bottom-Right Split: Live v(t) Curve + Live 5/5 Detector Readiness */}
          <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
            {/* Velocity Profile Curve */}
            <section className="rounded-lg border border-zinc-800 bg-zinc-900">
              <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2">
                <div className="flex items-center gap-1.5">
                  <Activity
                    className="size-3.5 text-indigo-400"
                    strokeWidth={1.75}
                  />
                  <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
                    Live Velocity Curve v(t)
                  </h2>
                </div>
                <span className="font-mono text-[10px] text-zinc-400 tabular-nums">
                  t_peak = {m.tPeak.toFixed(3)}
                </span>
              </div>

              <div className="p-2.5">
                <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
                  <svg
                    viewBox={`0 0 ${CHART_W} ${CHART_H}`}
                    className="block h-auto w-full"
                    role="img"
                    aria-label="Live custom engine velocity profile curve"
                  >
                    {[0, 0.5, 1].map((frac) => {
                      const y = PAD_T + PLOT_H * (1 - frac);
                      return (
                        <g key={frac}>
                          <line
                            x1={PAD_L}
                            y1={y}
                            x2={CHART_W - PAD_R}
                            y2={y}
                            stroke="#1f1f24"
                          />
                          <text
                            x={PAD_L - 6}
                            y={y + 3}
                            textAnchor="end"
                            className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                          >
                            {Math.round(maxSpeed * frac)}
                          </text>
                        </g>
                      );
                    })}

                    <rect
                      x={bandX0}
                      y={PAD_T}
                      width={bandX1 - bandX0}
                      height={PLOT_H}
                      fill="rgba(99, 102, 241, 0.08)"
                    />
                    <text
                      x={(bandX0 + bandX1) / 2}
                      y={13}
                      textAnchor="middle"
                      className="fill-indigo-400/80 font-mono text-[8.5px]"
                    >
                      0.28–0.50
                    </text>

                    <path d={areaPath} fill="rgba(99, 102, 241, 0.12)" />
                    <path
                      d={linePath}
                      fill="none"
                      stroke="#818cf8"
                      strokeWidth="2"
                    />

                    <line
                      x1={tPeakX}
                      y1={PAD_T}
                      x2={tPeakX}
                      y2={PAD_T + PLOT_H}
                      stroke="#818cf8"
                      strokeDasharray="3 2"
                      strokeOpacity="0.75"
                    />
                    <circle
                      cx={tPeakX}
                      cy={tPeakY}
                      r="3"
                      fill="#09090b"
                      stroke="#818cf8"
                      strokeWidth="1.75"
                    />

                    {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
                      <text
                        key={tick}
                        x={PAD_L + tick * PLOT_W}
                        y={CHART_H - 7}
                        textAnchor="middle"
                        className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                      >
                        {tick.toFixed(2)}
                      </text>
                    ))}
                  </svg>
                </div>
              </div>
            </section>

            {/* Live 5/5 Detector Readiness Card */}
            <section className="flex flex-col justify-between rounded-lg border border-zinc-800 bg-zinc-900 p-3">
              <div>
                <div className="mb-2.5 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    {m.botRiskVerdict === "Human-Like" ? (
                      <ShieldCheck
                        className="size-3.5 text-indigo-400"
                        strokeWidth={1.75}
                      />
                    ) : (
                      <ShieldAlert
                        className="size-3.5 text-zinc-400"
                        strokeWidth={1.75}
                      />
                    )}
                    <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
                      Detector Readiness
                    </h2>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <span
                      data-testid="sandbox-human-score"
                      className="font-mono text-xs font-semibold text-zinc-200 tabular-nums"
                    >
                      {score}/100
                    </span>
                    <span
                      data-testid="sandbox-verdict-badge"
                      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums ${verdictStyle}`}
                    >
                      <span>{m.passCount}/5</span>
                      <span className="opacity-60">·</span>
                      <span>{m.botRiskVerdict}</span>
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {detectorRows.map((row) => (
                    <div
                      key={row.key}
                      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] transition-colors ${
                        row.passed
                          ? "border-indigo-500/30 bg-indigo-500/10 text-zinc-100"
                          : "border-zinc-800 bg-zinc-950 text-zinc-500"
                      }`}
                    >
                      {row.passed ? (
                        <CheckCircle2
                          className="size-3.5 shrink-0 text-indigo-400"
                          strokeWidth={2}
                        />
                      ) : (
                        <XCircle
                          className="size-3.5 shrink-0 text-zinc-600"
                          strokeWidth={1.75}
                        />
                      )}
                      <span className="font-medium">{row.label}</span>
                      <span className="font-mono text-[10px] text-zinc-400 tabular-nums">
                        {row.detail}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="mt-3 rounded border border-zinc-800/80 bg-zinc-950 px-2.5 py-1.5 font-mono text-[10px] text-zinc-400 tabular-nums">
                tremor {(m.tremorRatio * 100).toFixed(1)}% · peak{" "}
                {Math.round(m.peakSpeedPxPerSec).toLocaleString()} px/s · Fitts ID{" "}
                {m.fittsIdBits.toFixed(2)} bits
              </div>
            </section>
          </div>
        </div>
      </div>

      {/* Copy Engine Code (Python / TypeScript) Panel */}
      <section
        aria-label="Generated kinematics engine code"
        className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2">
          <div className="flex items-center gap-2">
            <Code2 className="size-3.5 text-indigo-400" strokeWidth={1.75} />
            <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
              Copy Engine Code (Python / TypeScript)
            </h2>
            <span className="hidden font-mono text-[10px] text-zinc-500 sm:inline">
              Synced live to your slider parameters
            </span>
          </div>

          <div className="flex items-center gap-2">
            <div
              role="group"
              aria-label="Generated code language"
              className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5"
            >
              <button
                type="button"
                aria-pressed={codeLang === "python"}
                onClick={() => setCodeLang("python")}
                className={`rounded px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  codeLang === "python"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-500 hover:text-zinc-300"
                }`}
              >
                Python
              </button>
              <button
                type="button"
                aria-pressed={codeLang === "typescript"}
                onClick={() => setCodeLang("typescript")}
                className={`rounded px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  codeLang === "typescript"
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-500 hover:text-zinc-300"
                }`}
              >
                TypeScript
              </button>
            </div>

            <button
              type="button"
              onClick={() => void handleCopyCode()}
              className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/40 bg-indigo-500/12 px-2.5 py-1 text-xs font-medium text-indigo-200 transition-colors hover:bg-indigo-500/20 active:scale-[0.97]"
            >
              {copied ? (
                <>
                  <Check className="size-3.5 text-indigo-300" strokeWidth={2} />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="size-3.5" strokeWidth={1.75} />
                  <span>Copy Code</span>
                </>
              )}
            </button>
          </div>
        </div>

        <pre
          data-testid="sandbox-generated-code"
          className="max-h-[300px] overflow-auto bg-zinc-950 p-3.5 font-mono text-[11px] leading-relaxed text-zinc-300 tabular-nums"
        >
          <code>{codeSnippet}</code>
        </pre>
      </section>
    </div>
  );
}

interface SliderRowProps {
  id: string;
  label: string;
  valueDisplay: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
}

function SliderRow({
  id,
  label,
  valueDisplay,
  hint,
  min,
  max,
  step,
  value,
  onChange,
}: SliderRowProps) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2 text-[11px]">
        <label htmlFor={id} className="font-medium text-zinc-200">
          {label}
        </label>
        <span className="font-mono font-medium text-indigo-300 tabular-nums">
          {valueDisplay}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1.5 w-full cursor-pointer accent-indigo-500"
      />
      <div className="flex items-center justify-between font-mono text-[9.5px] text-zinc-500 tabular-nums">
        <span>{min}</span>
        <span>{hint}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}
