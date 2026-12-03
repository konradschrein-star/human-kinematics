import {
  Activity,
  CheckCircle2,
  Gauge,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  ModelId,
  ReachBundle,
  SimulatedReach,
  ViewMode,
} from "../engine/types";
import { MODEL_ORDER, MODEL_SPECS } from "../engine/types";

interface TelemetryPanelProps {
  bundle: ReachBundle;
  viewMode: ViewMode;
  inspectedModel: ModelId;
  onSelectInspectedModel: (model: ModelId) => void;
  playheadMs: number;
}

const CHART_W = 380;
const CHART_H = 168;
const PAD_L = 40;
const PAD_R = 14;
const PAD_T = 22;
const PAD_B = 26;
const PLOT_W = CHART_W - PAD_L - PAD_R;
const PLOT_H = CHART_H - PAD_T - PAD_B;

function buildVelocityPath(
  reach: SimulatedReach,
  maxSpeed: number
): { linePath: string; areaPath: string } {
  const { samples, metrics } = reach;
  if (samples.length < 2 || maxSpeed <= 0) {
    return { linePath: "", areaPath: "" };
  }

  const duration = Math.max(1, metrics.durationMs);
  // Downsample politely if 1,000 Hz (> 140 points) for razor-crisp SVG paths
  const step = Math.max(1, Math.floor(samples.length / 130));
  const coords: Array<{ x: number; y: number }> = [];

  for (let i = 0; i < samples.length; i += step) {
    const s = samples[i];
    const u = Math.min(1, Math.max(0, s.t / duration));
    const x = PAD_L + u * PLOT_W;
    const y = PAD_T + PLOT_H - (Math.min(s.speed, maxSpeed) / maxSpeed) * PLOT_H;
    coords.push({ x, y });
  }
  const last = samples[samples.length - 1];
  const lastU = Math.min(1, Math.max(0, last.t / duration));
  coords.push({
    x: PAD_L + lastU * PLOT_W,
    y: PAD_T + PLOT_H - (Math.min(last.speed, maxSpeed) / maxSpeed) * PLOT_H,
  });

  const linePath = coords
    .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
    .join(" ");
  const baselineY = (PAD_T + PLOT_H).toFixed(1);
  const areaPath = `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${baselineY} L${coords[0].x.toFixed(1)},${baselineY} Z`;

  return { linePath, areaPath };
}

export function TelemetryPanel({
  bundle,
  viewMode,
  inspectedModel,
  onSelectInspectedModel,
  playheadMs,
}: TelemetryPanelProps) {
  const activeModel: ModelId =
    viewMode === "overlay" ? inspectedModel : viewMode;
  const activeReach = bundle[activeModel];
  const m = activeReach.metrics;

  const visibleModels: ModelId[] =
    viewMode === "overlay" ? ["linear", "windmouse", "sigma-lognormal"] : [viewMode];

  const maxSpeedRaw = Math.max(
    400,
    ...visibleModels.map((id) => bundle[id].metrics.peakSpeedPxPerSec)
  );
  // Clean ceiling tick rounded up to nearest 250 px/s
  const maxSpeed = Math.ceil(maxSpeedRaw / 250) * 250;

  const bandX0 = PAD_L + 0.28 * PLOT_W;
  const bandX1 = PAD_L + 0.50 * PLOT_W;
  const tPeakX = PAD_L + m.tPeak * PLOT_W;
  const tPeakY =
    PAD_T + PLOT_H - (Math.min(m.peakSpeedPxPerSec, maxSpeed) / maxSpeed) * PLOT_H;

  const playNorm = Math.min(1, Math.max(0, playheadMs / Math.max(1, m.durationMs)));
  const playX = PAD_L + playNorm * PLOT_W;

  const detectorRows: Array<{
    key: keyof typeof m.detectorChecks;
    label: string;
    detail: string;
    passed: boolean;
  }> = [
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
      ? "border-indigo-500/35 bg-indigo-500/10 text-indigo-300"
      : m.botRiskVerdict === "Borderline"
        ? "border-amber-500/30 bg-amber-500/10 text-amber-300/90"
        : "border-zinc-700 bg-zinc-800/80 text-zinc-400";

  return (
    <aside className="flex flex-col gap-3">
      {/* 1. Velocity Profile v(t) Chart Card */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900">
        <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2">
          <div className="flex items-center gap-2">
            <Activity className="size-3.5 text-indigo-400" strokeWidth={1.75} />
            <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
              Velocity Profile v(t)
            </h2>
          </div>

          {viewMode === "overlay" ? (
            <div className="flex items-center gap-1">
              {MODEL_ORDER.map((id) => {
                const selected = inspectedModel === id;
                const dotColor =
                  id === "sigma-lognormal"
                    ? "bg-indigo-400"
                    : id === "windmouse"
                      ? "bg-amber-500/80"
                      : "bg-zinc-500";
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => onSelectInspectedModel(id)}
                    className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                      selected
                        ? "border border-zinc-700 bg-zinc-800 text-zinc-100"
                        : "border border-transparent text-zinc-500 hover:text-zinc-300"
                    }`}
                    title={`Inspect ${MODEL_SPECS[id].label} telemetry`}
                  >
                    <span className={`size-1.5 rounded-full ${dotColor}`} />
                    <span>
                      {id === "sigma-lognormal"
                        ? "v4"
                        : id === "windmouse"
                          ? "WM"
                          : "LIN"}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
              t_peak = {m.tPeak.toFixed(3)}
            </span>
          )}
        </div>

        <div className="p-2.5">
          <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
            <svg
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              className="block h-auto w-full"
              role="img"
              aria-label="Velocity profile chart showing instantaneous speed versus normalized movement time"
            >
              {/* Horizontal reference grid lines */}
              {[0, 0.5, 1].map((frac) => {
                const y = PAD_T + PLOT_H * (1 - frac);
                const val = Math.round(maxSpeed * frac);
                return (
                  <g key={frac}>
                    <line
                      x1={PAD_L}
                      y1={y}
                      x2={CHART_W - PAD_R}
                      y2={y}
                      stroke="#1f1f24"
                      strokeWidth="1"
                    />
                    <text
                      x={PAD_L - 6}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {/* Human Plamondon t_peak band [0.28, 0.50] */}
              <rect
                x={bandX0}
                y={PAD_T}
                width={bandX1 - bandX0}
                height={PLOT_H}
                fill="rgba(99, 102, 241, 0.08)"
              />
              <line
                x1={bandX0}
                y1={PAD_T}
                x2={bandX0}
                y2={PAD_T + PLOT_H}
                stroke="rgba(129, 140, 248, 0.25)"
                strokeDasharray="2 3"
                strokeWidth="1"
              />
              <line
                x1={bandX1}
                y1={PAD_T}
                x2={bandX1}
                y2={PAD_T + PLOT_H}
                stroke="rgba(129, 140, 248, 0.25)"
                strokeDasharray="2 3"
                strokeWidth="1"
              />
              <text
                x={(bandX0 + bandX1) / 2}
                y={13}
                textAnchor="middle"
                className="fill-indigo-400/80 font-mono text-[8.5px]"
              >
                0.28–0.50
              </text>

              {/* Velocity curves */}
              {visibleModels.map((id) => {
                const spec = MODEL_SPECS[id];
                const reach = bundle[id];
                const { linePath, areaPath } = buildVelocityPath(reach, maxSpeed);
                const isPrimary = id === activeModel;
                return (
                  <g key={id}>
                    {id === "sigma-lognormal" && (
                      <path d={areaPath} fill="rgba(99, 102, 241, 0.11)" />
                    )}
                    <path
                      d={linePath}
                      fill="none"
                      stroke={spec.stroke}
                      strokeWidth={isPrimary ? 2 : 1.35}
                      strokeDasharray={spec.dashArray}
                      strokeOpacity={isPrimary ? 1 : 0.72}
                    />
                  </g>
                );
              })}

              {/* t_peak vertical crosshair for inspected model */}
              <line
                x1={tPeakX}
                y1={PAD_T}
                x2={tPeakX}
                y2={PAD_T + PLOT_H}
                stroke={MODEL_SPECS[activeModel].stroke}
                strokeWidth="1"
                strokeDasharray="3 2"
                strokeOpacity="0.8"
              />
              <circle
                cx={tPeakX}
                cy={tPeakY}
                r="3.2"
                fill="#09090b"
                stroke={MODEL_SPECS[activeModel].stroke}
                strokeWidth="1.75"
              />

              {/* Live playback time marker */}
              {playNorm > 0 && playNorm < 1 && (
                <line
                  x1={playX}
                  y1={PAD_T}
                  x2={playX}
                  y2={PAD_T + PLOT_H}
                  stroke="#e4e4e7"
                  strokeWidth="1"
                  strokeOpacity="0.45"
                />
              )}

              {/* X-axis labels */}
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                const x = PAD_L + tick * PLOT_W;
                return (
                  <text
                    key={tick}
                    x={x}
                    y={CHART_H - 7}
                    textAnchor="middle"
                    className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                  >
                    {tick.toFixed(2)}
                  </text>
                );
              })}
              <text
                x={PAD_L - 6}
                y={PAD_T - 4}
                textAnchor="end"
                className="fill-zinc-500 font-mono text-[8.5px]"
              >
                px/s
              </text>
            </svg>
          </div>
        </div>
      </section>

      {/* 2. Six Tabular Telemetry Cards */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3">
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Gauge className="size-3.5 text-zinc-400" strokeWidth={1.75} />
            <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
              Biomechanics Telemetry
            </h2>
          </div>
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${MODEL_SPECS[activeModel].badgeClass}`}
          >
            {MODEL_SPECS[activeModel].shortLabel}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <MetricTile
            label="Path Ratio"
            value={`${m.pathRatio.toFixed(3)}x`}
            sub={`${Math.round(m.pathLengthPx)} / ${Math.round(m.distancePx)} px`}
            highlight={m.detectorChecks.curvatureBand}
          />
          <MetricTile
            label="Peak Time (t_peak)"
            value={m.tPeak.toFixed(3)}
            sub="human [0.28–0.50]"
            highlight={m.tPeak >= 0.28 && m.tPeak <= 0.5}
          />
          <MetricTile
            label="Peak Speed"
            value={`${Math.round(m.peakSpeedPxPerSec).toLocaleString()} px/s`}
            sub={`mean ${Math.round(m.meanSpeedPxPerSec).toLocaleString()} px/s`}
          />
          <MetricTile
            label="Lateral Bow"
            value={`${m.lateralBowPct.toFixed(1)}%`}
            sub={`${Math.abs(m.lateralBowPx).toFixed(1)} px chord dev`}
            highlight={m.lateralBowPct >= 1.8 && m.lateralBowPct <= 16.5}
          />
          <MetricTile
            label="Polling / Samples"
            value={
              activeModel === "sigma-lognormal"
                ? `${m.pollingRateHz.toLocaleString()} Hz · ${m.sampleCount}`
                : `~60 Hz · ${m.sampleCount}`
            }
            sub={`${m.samplesPerFrame.toFixed(1)} samples / 60Hz fr`}
            highlight={m.detectorChecks.coalescedSubSamples}
          />
          <MetricTile
            label="Fitts Index (ID)"
            value={`${m.fittsIdBits.toFixed(2)} bits`}
            sub={`MT ${Math.round(m.durationMs)} ms · W ${activeReach.targetWidthPx}px`}
          />
        </div>
      </section>

      {/* 3. Detector Readiness Strip */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3">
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

          <span
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums ${verdictStyle}`}
          >
            <span>{m.passCount}/5</span>
            <span className="opacity-60">·</span>
            <span>{m.botRiskVerdict}</span>
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {detectorRows.map((row) => (
            <div
              key={row.key}
              title={`${row.label}: ${row.detail} (${row.passed ? "PASS" : "FAIL"})`}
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
      </section>
    </aside>
  );
}

interface MetricTileProps {
  label: string;
  value: string;
  sub: string;
  highlight?: boolean;
}

function MetricTile({ label, value, sub, highlight }: MetricTileProps) {
  return (
    <div className="rounded-md border border-zinc-800/90 bg-zinc-950 px-2.5 py-2">
      <div className="text-[10px] font-medium tracking-wide text-zinc-500 uppercase">
        {label}
      </div>
      <div
        className={`mt-0.5 font-mono text-sm font-semibold tabular-nums ${
          highlight ? "text-zinc-100" : "text-zinc-200"
        }`}
      >
        {value}
      </div>
      <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500 tabular-nums">
        {sub}
      </div>
    </div>
  );
}
