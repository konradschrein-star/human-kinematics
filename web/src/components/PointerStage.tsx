import { useMemo, useRef, useState } from "react";
import {
  CircleDot,
  Crosshair,
  Flame,
  Layers,
  Play,
  RotateCcw,
  Shuffle,
  Spline,
  ZoomIn,
} from "lucide-react";
import {
  buildSpeedHeatSegments,
  VELOCITY_HEAT_GRADIENT_CSS,
  velocityToHeatColor,
} from "../engine/kinematics";
import type {
  ModelId,
  Point2D,
  ReachBundle,
  SimulatedReach,
  TrajectorySample,
  ViewMode,
} from "../engine/types";
import {
  MODEL_SPECS,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "../engine/types";

export interface StageLayerOptions {
  showSpeedHeat: boolean;
  showVelocityDots: boolean;
  showCurvatureChord: boolean;
  showCoalescing: boolean;
  showLandingZoom: boolean;
}

interface PointerStageProps {
  bundle: ReachBundle;
  ghostTrails: SimulatedReach[];
  viewMode: ViewMode;
  inspectedModel: ModelId;
  layers: StageLayerOptions;
  onToggleLayer: (key: keyof StageLayerOptions) => void;
  playheadMs: number;
  maxDurationMs: number;
  isPlaying: boolean;
  onScrubPlayhead: (ms: number) => void;
  onDispatchTarget: (target: Point2D) => void;
  onReplay: () => void;
  onNewSeed: () => void;
  fittsRing: {
    active: boolean;
    targets: Point2D[];
    activeTargetIdx: number;
    stepNumber: number;
    totalSteps: number;
  };
}

function sampleAtTime(
  samples: TrajectorySample[],
  tMs: number
): TrajectorySample {
  if (samples.length === 0) {
    return {
      x: 0,
      y: 0,
      t: 0,
      vx: 0,
      vy: 0,
      speed: 0,
      curvature: 0,
      coalescedFrame: 0,
      isCoalescedSubsample: false,
    };
  }
  if (tMs <= samples[0].t) return samples[0];
  const last = samples[samples.length - 1];
  if (tMs >= last.t) return last;

  // Binary search for fast O(log N) lookup even at 1,000 Hz
  let lo = 0;
  let hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= tMs) lo = mid;
    else hi = mid;
  }
  const a = samples[lo];
  const b = samples[hi];
  const span = Math.max(1e-6, b.t - a.t);
  const frac = (tMs - a.t) / span;
  return {
    ...a,
    x: a.x + (b.x - a.x) * frac,
    y: a.y + (b.y - a.y) * frac,
    t: tMs,
    speed: a.speed + (b.speed - a.speed) * frac,
  };
}

function buildSvgPolylineUpTo(
  samples: TrajectorySample[],
  tMs: number,
  maxPoints = 240
): string {
  if (samples.length === 0) return "";
  const visible: TrajectorySample[] = [];
  for (let i = 0; i < samples.length; i += 1) {
    if (samples[i].t <= tMs) {
      visible.push(samples[i]);
    } else {
      break;
    }
  }
  if (visible.length === 0) return "";

  const step = Math.max(1, Math.floor(visible.length / maxPoints));
  const parts: string[] = [];
  for (let i = 0; i < visible.length; i += step) {
    parts.push(`${i === 0 ? "M" : "L"}${visible[i].x.toFixed(1)},${visible[i].y.toFixed(1)}`);
  }

  const head = sampleAtTime(samples, tMs);
  parts.push(`L${head.x.toFixed(1)},${head.y.toFixed(1)}`);
  return parts.join(" ");
}

function extractUniformTimeDots(
  samples: TrajectorySample[],
  tMs: number,
  intervalMs = 22
): Point2D[] {
  if (samples.length < 2) return [];
  const endT = Math.min(tMs, samples[samples.length - 1].t);
  const pts: Point2D[] = [];
  for (let t = intervalMs; t < endT - 4; t += intervalMs) {
    const pt = sampleAtTime(samples, t);
    pts.push({ x: pt.x, y: pt.y });
  }
  return pts;
}

export function PointerStage({
  bundle,
  ghostTrails,
  viewMode,
  inspectedModel,
  layers,
  onToggleLayer,
  playheadMs,
  maxDurationMs,
  isPlaying,
  onScrubPlayhead,
  onDispatchTarget,
  onReplay,
  onNewSeed,
  fittsRing,
}: PointerStageProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverPoint, setHoverPoint] = useState<Point2D | null>(null);

  const primaryModel: ModelId =
    viewMode === "overlay" ? inspectedModel : viewMode;
  const primaryReach = bundle[primaryModel];
  const { start, target, targetWidthPx } = primaryReach;

  const visibleModels: ModelId[] =
    viewMode === "overlay"
      ? ["linear", "windmouse", "sigma-lognormal"]
      : [viewMode];

  const reachAngleDeg = useMemo(() => {
    const rad = Math.atan2(target.y - start.y, target.x - start.x);
    return (rad * 180) / Math.PI;
  }, [start, target]);

  const toStageCoords = (clientX: number, clientY: number): Point2D | null => {
    const el = svgRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const rawX = ((clientX - rect.left) / rect.width) * STAGE_WIDTH;
    const rawY = ((clientY - rect.top) / rect.height) * STAGE_HEIGHT;
    return {
      x: Math.round(Math.min(STAGE_WIDTH - 24, Math.max(24, rawX))),
      y: Math.round(Math.min(STAGE_HEIGHT - 24, Math.max(24, rawY))),
    };
  };

  const handleStageClick = (e: React.MouseEvent<SVGSVGElement>): void => {
    const pt = toStageCoords(e.clientX, e.clientY);
    if (!pt) return;
    // Ignore tiny clicks practically on top of existing cursor
    if (Math.hypot(pt.x - target.x, pt.y - target.y) < 18) return;
    onDispatchTarget(pt);
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>): void => {
    const pt = toStageCoords(e.clientX, e.clientY);
    setHoverPoint(pt);
  };

  // Smart 4-corner docking maximizing clearance from BOTH start and target
  const zoomCorner = useMemo(() => {
    const corners: Array<{ left: boolean; top: boolean; cx: number; cy: number }> = [
      { left: false, top: false, cx: STAGE_WIDTH - 96, cy: STAGE_HEIGHT - 96 },
      { left: true, top: false, cx: 96, cy: STAGE_HEIGHT - 96 },
      { left: true, top: true, cx: 96, cy: 96 },
      { left: false, top: true, cx: STAGE_WIDTH - 96, cy: 96 },
    ];
    let best = corners[0];
    let bestScore = -1;
    for (const c of corners) {
      const dStart = Math.hypot(c.cx - start.x, c.cy - start.y);
      const dTarget = Math.hypot(c.cx - target.x, c.cy - target.y);
      const minClearance = Math.min(dStart, dTarget);
      if (minClearance > bestScore) {
        bestScore = minClearance;
        best = c;
      }
    }
    return best;
  }, [start.x, start.y, target.x, target.y]);
  const zoomDockLeft = zoomCorner.left;
  const zoomDockTop = zoomCorner.top;
  const zoomRadius = 22; // 44x44 px source window magnified 4x into 176x176 px

  const layerToggles: Array<{
    key: keyof StageLayerOptions;
    label: string;
    shortLabel: string;
    icon: typeof CircleDot;
  }> = [
    {
      key: "showSpeedHeat",
      label: "Speed Heat Trail (velocity-encoded segments)",
      shortLabel: "Speed Heat",
      icon: Flame,
    },
    {
      key: "showVelocityDots",
      label: "Velocity Dots",
      shortLabel: "Velocity Dots",
      icon: CircleDot,
    },
    {
      key: "showCurvatureChord",
      label: "Curvature Chord",
      shortLabel: "Chord",
      icon: Spline,
    },
    {
      key: "showCoalescing",
      label: "Browser Coalescing (60 Hz)",
      shortLabel: "Coalescing 60Hz",
      icon: Layers,
    },
    {
      key: "showLandingZoom",
      label: "4x Landing Zoom",
      shortLabel: "4x Zoom",
      icon: ZoomIn,
    },
  ];

  // Grid line arrays memoized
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

  return (
    <section className="flex flex-col overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900">
      {/* Stage Top Telemetry & Layer Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/90 px-3.5 py-2">
        <div className="flex min-w-0 items-center gap-2 font-mono text-[11px] text-zinc-400 tabular-nums">
          <Crosshair className="size-3.5 shrink-0 text-indigo-400" strokeWidth={1.75} />
          <span className="truncate">
            ({Math.round(start.x)}, {Math.round(start.y)}) → (
            {Math.round(target.x)}, {Math.round(target.y)})
          </span>
          <span className="text-zinc-600">·</span>
          <span className="text-zinc-300">
            {Math.round(primaryReach.metrics.distancePx)} px
          </span>
          <span className="hidden text-zinc-600 sm:inline">·</span>
          <span className="hidden text-zinc-400 sm:inline">
            {reachAngleDeg.toFixed(1)} deg
          </span>
          {hoverPoint && (
            <>
              <span className="hidden text-zinc-700 xl:inline">|</span>
              <span className="hidden text-zinc-500 xl:inline">
                cursor ({hoverPoint.x}, {hoverPoint.y})
              </span>
            </>
          )}
        </div>

        {/* Layer Toggles */}
        <div className="flex flex-wrap items-center gap-1">
          {layerToggles.map((toggle) => {
            const Icon = toggle.icon;
            const active = layers[toggle.key];
            return (
              <button
                key={toggle.key}
                type="button"
                aria-pressed={active}
                title={toggle.label}
                onClick={() => onToggleLayer(toggle.key)}
                className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium transition-colors active:scale-[0.97] ${
                  active
                    ? "border-indigo-500/35 bg-indigo-500/12 text-indigo-200"
                    : "border-zinc-800 bg-zinc-950 text-zinc-500 hover:border-zinc-700 hover:text-zinc-300"
                }`}
              >
                <Icon className="size-3" strokeWidth={1.75} />
                <span>{toggle.shortLabel}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Calibrated Coordinate Grid Canvas */}
      <div className="relative bg-zinc-950 select-none">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${STAGE_WIDTH} ${STAGE_HEIGHT}`}
          onClick={handleStageClick}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverPoint(null)}
          className="block aspect-[840/500] w-full cursor-crosshair"
          role="application"
          aria-label="Interactive neuromotor pointer trajectory stage. Click anywhere to dispatch a simulated reach."
        >
          {/* Minor 20px calibration grid */}
          <g stroke="#141418" strokeWidth="0.75">
            {gridLines.minorX.map((x) => (
              <line key={`mx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
            ))}
            {gridLines.minorY.map((y) => (
              <line key={`my-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
            ))}
          </g>

          {/* Major 100px calibration grid + coordinate labels */}
          <g stroke="#202026" strokeWidth="1">
            {gridLines.majorX.map((x) => (
              <line key={`jx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
            ))}
            {gridLines.majorY.map((y) => (
              <line key={`jy-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
            ))}
          </g>

          <g className="fill-zinc-600 font-mono text-[9.5px] tabular-nums">
            {gridLines.majorX.map((x) => (
              <text key={`lx-${x}`} x={x + 4} y={13}>
                {x}
              </text>
            ))}
            {gridLines.majorY.map((y) => (
              <text key={`ly-${y}`} x={6} y={y - 4}>
                {y}
              </text>
            ))}
          </g>

          {/* Fitts 8-Target ISO 9241-9 Ring Overlay */}
          {fittsRing.active && (
            <g>
              <circle
                cx={STAGE_WIDTH / 2}
                cy={STAGE_HEIGHT / 2}
                r={178}
                fill="none"
                stroke="#27272a"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              {fittsRing.targets.map((pt, idx) => {
                const isNext = idx === fittsRing.activeTargetIdx;
                return (
                  <g key={`ring-${idx}`}>
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={targetWidthPx / 2}
                      fill={
                        isNext
                          ? "rgba(99, 102, 241, 0.14)"
                          : "rgba(24, 24, 27, 0.7)"
                      }
                      stroke={isNext ? "#818cf8" : "#3f3f46"}
                      strokeWidth={isNext ? 1.5 : 1}
                    />
                    <text
                      x={pt.x}
                      y={pt.y + 3}
                      textAnchor="middle"
                      className={`font-mono text-[9px] tabular-nums ${
                        isNext ? "fill-indigo-300" : "fill-zinc-500"
                      }`}
                    >
                      T{idx + 1}
                    </text>
                  </g>
                );
              })}
            </g>
          )}

          {/* Historical Ghost Trails (e.g., during Fitts Ring or multi-click exploration) */}
          {ghostTrails.map((trail, idx) => {
            const d = buildSvgPolylineUpTo(
              trail.samples,
              trail.metrics.durationMs,
              120
            );
            const opacity = Math.max(0.08, 0.24 - idx * 0.02);
            return (
              <path
                key={`${trail.id}-${idx}`}
                d={d}
                fill="none"
                stroke={MODEL_SPECS[trail.model].stroke}
                strokeWidth="1.25"
                strokeOpacity={opacity}
              />
            );
          })}

          {/* Curvature Chord & Peak Lateral Bow Callout */}
          {layers.showCurvatureChord && (
            <g>
              <line
                x1={start.x}
                y1={start.y}
                x2={target.x}
                y2={target.y}
                stroke="#3f3f46"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              {primaryReach.metrics.lateralBowPct >= 0.5 && (() => {
                const bx = primaryReach.metrics.bowPoint.x;
                const by = primaryReach.metrics.bowPoint.y;
                const dx = bx - primaryReach.metrics.bowChordPoint.x;
                const dy = by - primaryReach.metrics.bowChordPoint.y;
                const mag = Math.max(1, Math.hypot(dx, dy));
                const lx = bx + (dx / mag) * 14;
                const ly = by + (dy / mag) * 14 + (dy >= 0 ? 8 : -2);
                return (
                  <g>
                    <line
                      x1={primaryReach.metrics.bowChordPoint.x}
                      y1={primaryReach.metrics.bowChordPoint.y}
                      x2={bx}
                      y2={by}
                      stroke="#818cf8"
                      strokeOpacity="0.65"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                    />
                    <circle cx={bx} cy={by} r="2.5" fill="#818cf8" />
                    <text
                      x={lx}
                      y={ly}
                      textAnchor="middle"
                      className="fill-indigo-300/95 font-mono text-[10px] tabular-nums"
                    >
                      bow {primaryReach.metrics.lateralBowPct.toFixed(1)}% (
                      {Math.abs(primaryReach.metrics.lateralBowPx).toFixed(0)}px)
                    </text>
                  </g>
                );
              })()}
            </g>
          )}

          {/* Active Model Trajectories */}
          {visibleModels.map((modelId) => {
            const reach = bundle[modelId];
            const spec = MODEL_SPECS[modelId];
            const pathD = buildSvgPolylineUpTo(reach.samples, playheadMs, 280);
            const head = sampleAtTime(reach.samples, playheadMs);
            const isPrimary = modelId === primaryModel;
            const useHeatTrail = layers.showSpeedHeat && isPrimary;
            const heatSegments = useHeatTrail
              ? buildSpeedHeatSegments(
                  reach.samples,
                  playheadMs,
                  reach.metrics.peakSpeedPxPerSec,
                  155
                )
              : [];
            const headStroke = useHeatTrail
              ? velocityToHeatColor(
                  head.speed / Math.max(1, reach.metrics.peakSpeedPxPerSec)
                )
              : spec.stroke;

            const velDots = layers.showVelocityDots
              ? extractUniformTimeDots(reach.samples, playheadMs, 22)
              : [];

            // Browser 60 Hz frame boundaries + intra-frame coalesced sub-samples
            const coalescedSubsamples: TrajectorySample[] = [];
            const frameBoundaryEvents: TrajectorySample[] = [];
            if (layers.showCoalescing && modelId === "sigma-lognormal") {
              const stride = reach.pollingRateHz === 1000 ? 2 : 1;
              for (let i = 0; i < reach.samples.length; i += 1) {
                const s = reach.samples[i];
                if (s.t > playheadMs) break;
                if (!s.isCoalescedSubsample) {
                  frameBoundaryEvents.push(s);
                } else if (i % stride === 0) {
                  coalescedSubsamples.push(s);
                }
              }
            }

            return (
              <g key={modelId}>
                {/* Main Path: Velocity Heat-Encoded Segments or Model Monochrome Stroke */}
                {useHeatTrail ? (
                  <g data-testid="speed-heat-trail">
                    {heatSegments.map((seg, idx) => (
                      <line
                        key={`sh-${modelId}-${idx}`}
                        x1={seg.x1.toFixed(1)}
                        y1={seg.y1.toFixed(1)}
                        x2={seg.x2.toFixed(1)}
                        y2={seg.y2.toFixed(1)}
                        stroke={seg.color}
                        strokeWidth={2.5}
                        strokeLinecap="round"
                      />
                    ))}
                  </g>
                ) : (
                  <path
                    d={pathD}
                    fill="none"
                    stroke={spec.stroke}
                    strokeWidth={isPrimary ? 2.15 : 1.5}
                    strokeDasharray={spec.dashArray}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeOpacity={isPrimary ? 1 : 0.72}
                  />
                )}

                {/* Browser Coalescing Sub-Samples vs 60 Hz Frame Boundaries */}
                {layers.showCoalescing && modelId === "sigma-lognormal" && (
                  <g>
                    {coalescedSubsamples.map((s, idx) => (
                      <circle
                        key={`cs-${idx}`}
                        cx={s.x}
                        cy={s.y}
                        r="1.15"
                        fill="#818cf8"
                        fillOpacity="0.48"
                      />
                    ))}
                    {frameBoundaryEvents.map((s, idx) => (
                      <circle
                        key={`fb-${idx}`}
                        cx={s.x}
                        cy={s.y}
                        r="3.1"
                        fill="#09090b"
                        stroke="#a5b4fc"
                        strokeWidth="1.2"
                      />
                    ))}
                  </g>
                )}

                {/* Uniform Time-Spaced Velocity Dots */}
                {layers.showVelocityDots && (
                  <g>
                    {velDots.map((dot, idx) => (
                      <circle
                        key={`vd-${modelId}-${idx}`}
                        cx={dot.x}
                        cy={dot.y}
                        r={isPrimary ? 2.2 : 1.65}
                        fill={spec.stroke}
                        fillOpacity={isPrimary ? 0.92 : 0.65}
                      />
                    ))}
                  </g>
                )}

                {/* Live Animated Playhead Cursor */}
                <g transform={`translate(${head.x.toFixed(1)}, ${head.y.toFixed(1)})`}>
                  <circle
                    r={isPrimary ? 5.5 : 4.2}
                    fill="#09090b"
                    stroke={headStroke}
                    strokeWidth={isPrimary ? 2 : 1.5}
                  />
                  <circle r={1.8} fill={headStroke} />
                </g>
              </g>
            );
          })}

          {/* Origin Marker */}
          <g transform={`translate(${start.x}, ${start.y})`}>
            <circle
              r="5"
              fill="#09090b"
              stroke="#71717a"
              strokeWidth="1.4"
            />
            <line x1="-8" y1="0" x2="8" y2="0" stroke="#52525b" strokeWidth="1" />
            <line x1="0" y1="-8" x2="0" y2="8" stroke="#52525b" strokeWidth="1" />
            <text
              x="9"
              y="-8"
              className="fill-zinc-500 font-mono text-[9px] uppercase"
            >
              ORIGIN
            </text>
          </g>

          {/* Target Aperture Reticle */}
          <g transform={`translate(${target.x}, ${target.y})`}>
            <circle
              r={targetWidthPx / 2}
              fill="rgba(99, 102, 241, 0.06)"
              stroke="#6366f1"
              strokeOpacity="0.6"
              strokeWidth="1.25"
              strokeDasharray="3 3"
            />
            <line
              x1={-targetWidthPx / 2 - 5}
              y1="0"
              x2={targetWidthPx / 2 + 5}
              y2="0"
              stroke="#52525b"
              strokeWidth="0.9"
            />
            <line
              x1="0"
              y1={-targetWidthPx / 2 - 5}
              x2="0"
              y2={targetWidthPx / 2 + 5}
              stroke="#52525b"
              strokeWidth="0.9"
            />
            <circle r="2.2" fill="#e4e4e7" />
            <text
              x={targetWidthPx / 2 + 6}
              y="-7"
              className="fill-zinc-300 font-mono text-[9.5px] tabular-nums"
            >
              TARGET · W={targetWidthPx}px
            </text>
          </g>

          {/* Interactive Hover Target Preview */}
          {hoverPoint && (
            <g
              pointerEvents="none"
              transform={`translate(${hoverPoint.x}, ${hoverPoint.y})`}
            >
              <circle
                r={targetWidthPx / 2}
                fill="none"
                stroke="#52525b"
                strokeDasharray="2 3"
                strokeWidth="1"
              />
              <line x1="-6" y1="0" x2="6" y2="0" stroke="#71717a" strokeWidth="1" />
              <line x1="0" y1="-6" x2="0" y2="6" stroke="#71717a" strokeWidth="1" />
            </g>
          )}
        </svg>

        {/* Fitts Ring Progress Badge */}
        {fittsRing.active && (
          <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-md border border-indigo-500/35 bg-zinc-950/90 px-2.5 py-1 font-mono text-[11px] text-indigo-300 tabular-nums">
            <Play className="size-3 fill-indigo-400 text-indigo-400" />
            <span>
              Fitts ISO 9241-9 Ring · Reach {fittsRing.stepNumber}/
              {fittsRing.totalSteps}
            </span>
          </div>
        )}

        {/* 4x Landing Zoom Microscope Inset */}
        {layers.showLandingZoom && (
          <div
            className={`pointer-events-none absolute overflow-hidden rounded-md border border-zinc-700/80 bg-zinc-950/95 ${
              zoomDockLeft ? "left-3" : "right-3"
            } ${zoomDockTop ? "top-3" : "bottom-3"}`}
            style={{ width: 168 }}
          >
            <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/90 px-2 py-1 font-mono text-[9.5px] text-zinc-300 tabular-nums">
              <span className="flex items-center gap-1">
                <ZoomIn className="size-3 text-indigo-400" strokeWidth={1.75} />
                4x LANDING
              </span>
              <span className="text-zinc-400">
                err {primaryReach.metrics.landingErrorPx.toFixed(1)}px
              </span>
            </div>

            <svg
              viewBox={`${target.x - zoomRadius} ${target.y - zoomRadius} ${
                zoomRadius * 2
              } ${zoomRadius * 2}`}
              className="block h-[142px] w-full bg-zinc-950"
              aria-label="4x landing zoom magnification of target settle"
            >
              {/* 5px magnified reticle grid */}
              {[-15, -10, -5, 0, 5, 10, 15].map((off) => (
                <g key={off}>
                  <line
                    x1={target.x + off}
                    y1={target.y - zoomRadius}
                    x2={target.x + off}
                    y2={target.y + zoomRadius}
                    stroke={off === 0 ? "#27272a" : "#16161a"}
                    strokeWidth={off === 0 ? 0.35 : 0.25}
                  />
                  <line
                    x1={target.x - zoomRadius}
                    y1={target.y + off}
                    x2={target.x + zoomRadius}
                    y2={target.y + off}
                    stroke={off === 0 ? "#27272a" : "#16161a"}
                    strokeWidth={off === 0 ? 0.35 : 0.25}
                  />
                </g>
              ))}

              {/* Target aperture boundary inside 4x inset */}
              <circle
                cx={target.x}
                cy={target.y}
                r={targetWidthPx / 2}
                fill="rgba(99, 102, 241, 0.06)"
                stroke="#6366f1"
                strokeOpacity="0.65"
                strokeDasharray="1.2 1.2"
                strokeWidth="0.45"
              />
              <circle cx={target.x} cy={target.y} r="0.65" fill="#e4e4e7" />

              {/* Magnified approach curves and HID landing sub-samples */}
              {visibleModels.map((modelId) => {
                const reach = bundle[modelId];
                const spec = MODEL_SPECS[modelId];
                const isPrimaryZoom = modelId === primaryModel;
                const d = buildSvgPolylineUpTo(reach.samples, playheadMs, 420);
                const terminalSamples = reach.samples.filter(
                  (s) =>
                    s.t <= playheadMs &&
                    Math.abs(s.x - target.x) <= zoomRadius + 2 &&
                    Math.abs(s.y - target.y) <= zoomRadius + 2
                );
                const zoomHeatSegments =
                  layers.showSpeedHeat && isPrimaryZoom && terminalSamples.length >= 2
                    ? buildSpeedHeatSegments(
                        terminalSamples,
                        playheadMs,
                        reach.metrics.peakSpeedPxPerSec,
                        90
                      )
                    : [];
                return (
                  <g key={`zoom-${modelId}`}>
                    {zoomHeatSegments.length > 0 ? (
                      zoomHeatSegments.map((seg, idx) => (
                        <line
                          key={`zsh-${idx}`}
                          x1={seg.x1}
                          y1={seg.y1}
                          x2={seg.x2}
                          y2={seg.y2}
                          stroke={seg.color}
                          strokeWidth={0.78}
                          strokeLinecap="round"
                        />
                      ))
                    ) : (
                      <path
                        d={d}
                        fill="none"
                        stroke={spec.stroke}
                        strokeWidth={isPrimaryZoom ? 0.7 : 0.45}
                        strokeDasharray={
                          modelId === "linear" ? "1.4 1.1" : undefined
                        }
                      />
                    )}
                    {terminalSamples.map((s, idx) => (
                      <circle
                        key={`zpt-${modelId}-${idx}`}
                        cx={s.x}
                        cy={s.y}
                        r={s.isCoalescedSubsample ? 0.42 : 0.7}
                        fill={s.isCoalescedSubsample ? spec.stroke : "#09090b"}
                        stroke={spec.stroke}
                        strokeWidth={s.isCoalescedSubsample ? 0 : 0.35}
                        fillOpacity={s.isCoalescedSubsample ? 0.7 : 1}
                      />
                    ))}
                  </g>
                );
              })}
            </svg>
          </div>
        )}
      </div>

      {/* Stage Footer: Legend + Speed Scale + Playback Scrub + Seed */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-900/70 px-3.5 py-2">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
          {layers.showSpeedHeat && (
            <div
              data-testid="speed-heat-legend"
              className="inline-flex items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-400 tabular-nums"
              title="Velocity heatmap normalized to peak speed of inspected trajectory"
            >
              <span className="text-zinc-500">v(t)</span>
              <span>0</span>
              <span
                className="h-1.5 w-16 rounded-full sm:w-20"
                style={{ background: VELOCITY_HEAT_GRADIENT_CSS }}
                aria-hidden="true"
              />
              <span className="text-zinc-200">
                {Math.round(
                  primaryReach.metrics.peakSpeedPxPerSec
                ).toLocaleString()}{" "}
                px/s
              </span>
            </div>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 rounded-full bg-indigo-400" />
            <span className="text-zinc-300">Sigma-Lognormal v4</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 rounded-full bg-amber-500/80" />
            <span>WindMouse</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3.5 border-t border-dashed border-zinc-500" />
            <span>Linear Robot</span>
          </span>
          {!layers.showSpeedHeat && (
            <>
              <span className="hidden text-zinc-600 xl:inline">·</span>
              <span className="hidden text-zinc-500 xl:inline">
                Click anywhere on grid to dispatch reach
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          <input
            type="range"
            aria-label="Trajectory playback progress"
            min={0}
            max={Math.max(1, Math.round(maxDurationMs))}
            value={Math.min(Math.round(playheadMs), Math.round(maxDurationMs))}
            onChange={(e) => onScrubPlayhead(Number(e.target.value))}
            className="h-1 w-24 accent-indigo-500 sm:w-32"
          />
          <span className="w-[84px] text-right font-mono text-[11px] text-zinc-400 tabular-nums">
            {Math.round(Math.min(playheadMs, maxDurationMs))} /{" "}
            {Math.round(maxDurationMs)} ms
          </span>

          <button
            type="button"
            onClick={onNewSeed}
            title="Resample stochastic neuromotor trial seed"
            className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.97]"
          >
            <Shuffle className="size-3" strokeWidth={1.75} />
            <span className="hidden sm:inline">Seed</span>
          </button>

          <button
            type="button"
            onClick={onReplay}
            title="Replay animation"
            className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.97]"
          >
            <RotateCcw
              className={`size-3 ${isPlaying ? "text-indigo-400" : ""}`}
              strokeWidth={1.75}
            />
            <span className="hidden sm:inline">Replay</span>
          </button>
        </div>
      </div>
    </section>
  );
}
