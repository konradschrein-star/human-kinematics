import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Crosshair,
  Flame,
  Hand,
  MousePointer2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Shuffle,
  XCircle,
} from "lucide-react";
import {
  analyzeCapturedReach,
  buildSpeedHeatSegments,
  computeHumanLikenessScore,
  generateSampleHumanCapture,
  simulateAllModels,
  VELOCITY_HEAT_GRADIENT_CSS,
} from "../engine/kinematics";
import type {
  BotRiskVerdict,
  CapturedReachEvaluation,
  ModelId,
  Point2D,
  RawPointerSample,
  ReachBundle,
  TrajectoryMetrics,
  TrajectorySample,
} from "../engine/types";
import {
  MODEL_SPECS,
  STAGE_HEIGHT,
  STAGE_WIDTH,
} from "../engine/types";

const CAPTURE_TARGET_WIDTH = 36;
const START_PAD_RADIUS = 22;
const TARGET_RADIUS = CAPTURE_TARGET_WIDTH / 2;

const TARGET_PAIRS: ReadonlyArray<{
  label: string;
  start: Point2D;
  target: Point2D;
}> = [
  { label: "Diagonal Up-Right", start: { x: 132, y: 342 }, target: { x: 706, y: 158 } },
  { label: "Diagonal Down-Right", start: { x: 118, y: 158 }, target: { x: 718, y: 344 } },
  { label: "Horizontal Return", start: { x: 704, y: 248 }, target: { x: 136, y: 252 } },
  { label: "Steep Precision Reach", start: { x: 242, y: 412 }, target: { x: 614, y: 98 } },
];

type CaptureStatus = "ready" | "recording" | "captured";

interface ComparisonEntry {
  key: "human" | ModelId;
  label: string;
  shortLabel: string;
  stroke: string;
  dashArray?: string;
  dotClass: string;
  samples: TrajectorySample[];
  metrics: TrajectoryMetrics;
  score: number;
}

const CHART_W = 380;
const CHART_H = 178;
const PAD_L = 40;
const PAD_R = 14;
const PAD_T = 22;
const PAD_B = 26;
const PLOT_W = CHART_W - PAD_L - PAD_R;
const PLOT_H = CHART_H - PAD_T - PAD_B;

function buildPolylinePath(
  samples: Array<{ x: number; y: number }>,
  maxPoints = 220
): string {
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

function buildVelocityCurvePath(
  samples: TrajectorySample[],
  durationMs: number,
  maxSpeed: number
): string {
  if (samples.length < 2 || maxSpeed <= 0) return "";
  const dur = Math.max(1, durationMs);
  const t0 = samples[0].t;
  const step = Math.max(1, Math.floor(samples.length / 130));
  const coords: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < samples.length; i += step) {
    const s = samples[i];
    const u = Math.min(1, Math.max(0, (s.t - t0) / dur));
    coords.push({
      x: PAD_L + u * PLOT_W,
      y: PAD_T + PLOT_H - (Math.min(s.speed, maxSpeed) / maxSpeed) * PLOT_H,
    });
  }
  const last = samples[samples.length - 1];
  coords.push({
    x: PAD_L + Math.min(1, Math.max(0, (last.t - t0) / dur)) * PLOT_W,
    y: PAD_T + PLOT_H - (Math.min(last.speed, maxSpeed) / maxSpeed) * PLOT_H,
  });
  return coords
    .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`)
    .join(" ");
}

function verdictPillClass(verdict: BotRiskVerdict): string {
  if (verdict === "Human-Like") {
    return "border-indigo-500/35 bg-indigo-500/12 text-indigo-300";
  }
  if (verdict === "Borderline") {
    return "border-amber-500/30 bg-amber-500/10 text-amber-300/90";
  }
  return "border-zinc-700 bg-zinc-800/80 text-zinc-400";
}

export function HumanCaptureLab() {
  const [pairIndex, setPairIndex] = useState(0);
  const [sampleVariant, setSampleVariant] = useState(0);
  const [status, setStatus] = useState<CaptureStatus>("ready");
  const [showSpeedHeat, setShowSpeedHeat] = useState(true);
  const [visibleSeries, setVisibleSeries] = useState<
    Record<"human" | ModelId, boolean>
  >({
    human: true,
    "sigma-lognormal": true,
    windmouse: true,
    linear: true,
  });

  const [livePreviewPoints, setLivePreviewPoints] = useState<Point2D[]>([]);
  const [captured, setCaptured] = useState<CapturedReachEvaluation | null>(null);
  const [baselines, setBaselines] = useState<ReachBundle | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const recordingRef = useRef(false);
  const rawBufferRef = useRef<RawPointerSample[]>([]);
  const targetEnteredRef = useRef(false);
  const settleTimerRef = useRef<number | null>(null);

  const pair = TARGET_PAIRS[pairIndex];

  const clearSettleTimer = useCallback((): void => {
    if (settleTimerRef.current !== null) {
      window.clearTimeout(settleTimerRef.current);
      settleTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => clearSettleTimer(), [clearSettleTimer]);

  const toStageCoords = useCallback(
    (clientX: number, clientY: number): Point2D | null => {
      const el = svgRef.current;
      if (!el) return null;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      return {
        x: Math.min(STAGE_WIDTH, Math.max(0, ((clientX - rect.left) / rect.width) * STAGE_WIDTH)),
        y: Math.min(STAGE_HEIGHT, Math.max(0, ((clientY - rect.top) / rect.height) * STAGE_HEIGHT)),
      };
    },
    []
  );

  const finalizeRecording = useCallback((): void => {
    if (!recordingRef.current) return;
    clearSettleTimer();
    recordingRef.current = false;
    targetEnteredRef.current = false;

    const raw = rawBufferRef.current;
    if (raw.length < 4) {
      setStatus("ready");
      setLivePreviewPoints([]);
      return;
    }

    const actualStart = { x: raw[0].x, y: raw[0].y };
    const actualEnd = { x: raw[raw.length - 1].x, y: raw[raw.length - 1].y };
    const evaluation = analyzeCapturedReach(
      raw,
      actualStart,
      pair.target,
      CAPTURE_TARGET_WIDTH,
      {
        label: "Your Hand (Live)",
        source: "live-mouse",
      }
    );

    const compareBundle = simulateAllModels(
      actualStart,
      actualEnd,
      CAPTURE_TARGET_WIDTH,
      500,
      4242 + pairIndex * 97 + raw.length
    );

    setCaptured(evaluation);
    setBaselines(compareBundle);
    setLivePreviewPoints([]);
    setStatus("captured");
  }, [clearSettleTimer, pair.target, pairIndex]);

  const beginRecordingAt = useCallback(
    (pt: Point2D, ts: number): void => {
      clearSettleTimer();
      recordingRef.current = true;
      targetEnteredRef.current = false;
      rawBufferRef.current = [{ x: pt.x, y: pt.y, t: ts }];
      setCaptured(null);
      setBaselines(null);
      setLivePreviewPoints([pt]);
      setStatus("recording");
    },
    [clearSettleTimer]
  );

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>): void => {
    const pt = toStageCoords(e.clientX, e.clientY);
    if (!pt) return;
    const distToStart = Math.hypot(pt.x - pair.start.x, pt.y - pair.start.y);
    const distToTarget = Math.hypot(pt.x - pair.target.x, pt.y - pair.target.y);

    if (distToStart <= START_PAD_RADIUS + 8) {
      beginRecordingAt(pt, e.timeStamp || performance.now());
      return;
    }

    if (recordingRef.current && distToTarget <= TARGET_RADIUS + 8) {
      rawBufferRef.current.push({
        x: pt.x,
        y: pt.y,
        t: e.timeStamp || performance.now(),
      });
      finalizeRecording();
    }
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>): void => {
    const nativeEvt = e.nativeEvent;
    const coalesced =
      typeof nativeEvt.getCoalescedEvents === "function"
        ? nativeEvt.getCoalescedEvents()
        : null;
    const eventList =
      coalesced && coalesced.length > 0 ? coalesced : [nativeEvt];

    for (const ev of eventList) {
      const pt = toStageCoords(ev.clientX, ev.clientY);
      if (!pt) continue;
      const ts = ev.timeStamp || performance.now();

      if (!recordingRef.current) {
        // Auto-arm & begin live capture the moment pointer touches Start pad while ready
        if (
          status === "ready" &&
          Math.hypot(pt.x - pair.start.x, pt.y - pair.start.y) <= START_PAD_RADIUS
        ) {
          beginRecordingAt(pt, ts);
        }
        continue;
      }

      const buf = rawBufferRef.current;
      // If user lingers inside Start pad before launching, keep resetting origin to launch point
      const distFromStart = Math.hypot(pt.x - pair.start.x, pt.y - pair.start.y);
      if (buf.length < 4 && distFromStart <= START_PAD_RADIUS * 0.65) {
        buf[0] = { x: pt.x, y: pt.y, t: ts };
        continue;
      }

      buf.push({ x: pt.x, y: pt.y, t: ts });

      const distToTarget = Math.hypot(pt.x - pair.target.x, pt.y - pair.target.y);
      if (
        !targetEnteredRef.current &&
        buf.length >= 6 &&
        distToTarget <= TARGET_RADIUS
      ) {
        targetEnteredRef.current = true;
        // Brief 75ms settle window captures authentic deceleration inside the aperture
        settleTimerRef.current = window.setTimeout(() => {
          finalizeRecording();
        }, 75);
      }
    }

    if (recordingRef.current && rawBufferRef.current.length > 0) {
      const buf = rawBufferRef.current;
      const stride = Math.max(1, Math.floor(buf.length / 120));
      const preview: Point2D[] = [];
      for (let i = 0; i < buf.length; i += stride) {
        preview.push({ x: buf[i].x, y: buf[i].y });
      }
      const last = buf[buf.length - 1];
      preview.push({ x: last.x, y: last.y });
      setLivePreviewPoints(preview);
    }
  };

  const handleLoadSampleHuman = (): void => {
    clearSettleTimer();
    recordingRef.current = false;
    targetEnteredRef.current = false;

    const sampleEval = generateSampleHumanCapture(
      pair.start,
      pair.target,
      CAPTURE_TARGET_WIDTH,
      sampleVariant
    );
    const compareBundle = simulateAllModels(
      sampleEval.start,
      sampleEval.target,
      CAPTURE_TARGET_WIDTH,
      500,
      5150 + pairIndex * 113 + sampleVariant * 37
    );

    setCaptured(sampleEval);
    setBaselines(compareBundle);
    setLivePreviewPoints([]);
    setStatus("captured");
    setSampleVariant((v) => v + 1);
  };

  const handleReset = (): void => {
    clearSettleTimer();
    recordingRef.current = false;
    targetEnteredRef.current = false;
    rawBufferRef.current = [];
    setCaptured(null);
    setBaselines(null);
    setLivePreviewPoints([]);
    setStatus("ready");
  };

  const handleNextTargetPair = (): void => {
    handleReset();
    setPairIndex((idx) => (idx + 1) % TARGET_PAIRS.length);
  };

  const toggleSeries = (key: "human" | ModelId): void => {
    setVisibleSeries((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const entries: ComparisonEntry[] = useMemo(() => {
    if (!captured || !baselines) return [];
    const list: ComparisonEntry[] = [
      {
        key: "human",
        label: "Your Hand",
        shortLabel: "Your Hand",
        stroke: "#e4e4e7",
        dotClass: "bg-zinc-100",
        samples: captured.samples,
        metrics: captured.metrics,
        score: captured.humanLikenessScore,
      },
      {
        key: "sigma-lognormal",
        label: "Sigma-Lognormal v4",
        shortLabel: "Human v4",
        stroke: MODEL_SPECS["sigma-lognormal"].stroke,
        dotClass: "bg-indigo-400",
        samples: baselines["sigma-lognormal"].samples,
        metrics: baselines["sigma-lognormal"].metrics,
        score: computeHumanLikenessScore(baselines["sigma-lognormal"].metrics),
      },
      {
        key: "windmouse",
        label: "WindMouse",
        shortLabel: "WindMouse",
        stroke: MODEL_SPECS.windmouse.stroke,
        dotClass: "bg-amber-500/80",
        samples: baselines.windmouse.samples,
        metrics: baselines.windmouse.metrics,
        score: computeHumanLikenessScore(baselines.windmouse.metrics),
      },
      {
        key: "linear",
        label: "Linear Robot",
        shortLabel: "Linear",
        stroke: MODEL_SPECS.linear.stroke,
        dashArray: MODEL_SPECS.linear.dashArray,
        dotClass: "bg-zinc-500",
        samples: baselines.linear.samples,
        metrics: baselines.linear.metrics,
        score: computeHumanLikenessScore(baselines.linear.metrics),
      },
    ];
    return list;
  }, [baselines, captured]);

  const humanHeatSegments = useMemo(() => {
    if (!captured || !showSpeedHeat) return [];
    return buildSpeedHeatSegments(
      captured.samples,
      captured.metrics.durationMs + 1,
      captured.metrics.peakSpeedPxPerSec,
      160
    );
  }, [captured, showSpeedHeat]);

  const maxChartSpeed = useMemo(() => {
    if (entries.length === 0) return 1500;
    const peak = Math.max(
      500,
      ...entries
        .filter((item) => visibleSeries[item.key])
        .map((item) => item.metrics.peakSpeedPxPerSec)
    );
    return Math.ceil(peak / 250) * 250;
  }, [entries, visibleSeries]);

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

  const bandX0 = PAD_L + 0.28 * PLOT_W;
  const bandX1 = PAD_L + 0.5 * PLOT_W;
  const chordDistPx = Math.round(
    Math.hypot(pair.target.x - pair.start.x, pair.target.y - pair.start.y)
  );
  const fittsIdBits = Math.log2(chordDistPx / CAPTURE_TARGET_WIDTH + 1);

  return (
    <div className="flex flex-col gap-3.5">
      {/* Control Strip */}
      <section
        aria-label="Live pointer capture controls"
        className="flex flex-wrap items-center justify-between gap-2.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3.5 py-2.5"
      >
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <MousePointer2
              className="size-4 text-indigo-400"
              strokeWidth={1.75}
            />
            <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
              Your Mouse vs. Sigma-Lognormal v4
            </h1>
          </div>

          <span className="hidden h-3.5 w-px bg-zinc-800 sm:inline-block" />

          <span
            data-testid="capture-status-badge"
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[11px] tabular-nums ${
              status === "recording"
                ? "border-indigo-500/45 bg-indigo-500/15 text-indigo-200"
                : status === "captured"
                  ? "border-zinc-700 bg-zinc-800 text-zinc-200"
                  : "border-zinc-800 bg-zinc-950 text-zinc-400"
            }`}
          >
            <span
              className={`size-1.5 rounded-full ${
                status === "recording"
                  ? "bg-indigo-400"
                  : status === "captured"
                    ? "bg-indigo-400"
                    : "bg-zinc-500"
              }`}
            />
            {status === "ready" && "Sweep START pad to TARGET aperture"}
            {status === "recording" &&
              `Recording pointermove (${rawBufferRef.current.length} samples)`}
            {status === "captured" &&
              captured &&
              `${captured.label} · ${captured.metrics.sampleCount} samples · ${captured.estimatedHz} Hz`}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleLoadSampleHuman}
            className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/50 bg-indigo-500 px-2.5 py-1 text-xs font-semibold text-white transition-colors hover:bg-indigo-400 active:scale-[0.97]"
          >
            <Hand className="size-3.5" strokeWidth={1.75} />
            <span>Load Sample Human Hand</span>
          </button>

          <button
            type="button"
            aria-pressed={showSpeedHeat}
            onClick={() => setShowSpeedHeat((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors active:scale-[0.97] ${
              showSpeedHeat
                ? "border-indigo-500/35 bg-indigo-500/12 text-indigo-200"
                : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200"
            }`}
          >
            <Flame className="size-3.5" strokeWidth={1.75} />
            <span>Speed Heat</span>
          </button>

          <button
            type="button"
            onClick={handleNextTargetPair}
            className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.97]"
          >
            <Shuffle className="size-3.5" strokeWidth={1.75} />
            <span>Next Target Pair</span>
          </button>

          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs font-medium text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-200 active:scale-[0.97]"
          >
            <RotateCcw className="size-3.5" strokeWidth={1.75} />
            <span>Reset</span>
          </button>
        </div>
      </section>

      {/* Main Split: 840x500 Capture Arena + Live Velocity & Scoreboard */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
        {/* Calibrated Capture Stage */}
        <section className="flex flex-col overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/90 px-3.5 py-2">
            <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-400 tabular-nums">
              <Crosshair
                className="size-3.5 shrink-0 text-indigo-400"
                strokeWidth={1.75}
              />
              <span>
                ({pair.start.x}, {pair.start.y}) → ({pair.target.x},{" "}
                {pair.target.y})
              </span>
              <span className="text-zinc-600">·</span>
              <span className="text-zinc-300">{chordDistPx} px</span>
              <span className="text-zinc-600">·</span>
              <span>W={CAPTURE_TARGET_WIDTH}px</span>
              <span className="hidden text-zinc-600 sm:inline">·</span>
              <span className="hidden sm:inline">
                ID {fittsIdBits.toFixed(2)} bits
              </span>
            </div>

            {/* Overlay Series Filters */}
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  { key: "human", label: "Your Hand", dot: "bg-zinc-100" },
                  {
                    key: "sigma-lognormal",
                    label: "Human v4",
                    dot: "bg-indigo-400",
                  },
                  {
                    key: "windmouse",
                    label: "WindMouse",
                    dot: "bg-amber-500/80",
                  },
                  { key: "linear", label: "Linear", dot: "bg-zinc-500" },
                ] as const
              ).map((item) => {
                const active = visibleSeries[item.key];
                return (
                  <button
                    key={item.key}
                    type="button"
                    aria-pressed={active}
                    onClick={() => toggleSeries(item.key)}
                    className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      active
                        ? "border-zinc-700 bg-zinc-800 text-zinc-100"
                        : "border-zinc-800 bg-zinc-950 text-zinc-500 hover:text-zinc-300"
                    }`}
                  >
                    <span className={`size-1.5 rounded-full ${item.dot}`} />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="relative bg-zinc-950 select-none">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${STAGE_WIDTH} ${STAGE_HEIGHT}`}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              className="block aspect-[840/500] w-full cursor-crosshair touch-none"
              role="application"
              aria-label="Live human pointer capture arena. Move your pointer from the Start pad into the Target aperture to compare against synthetic models."
            >
              {/* 20px minor grid */}
              <g stroke="#141418" strokeWidth="0.75">
                {gridLines.minorX.map((x) => (
                  <line key={`cmx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
                ))}
                {gridLines.minorY.map((y) => (
                  <line key={`cmy-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
                ))}
              </g>

              {/* 100px major grid */}
              <g stroke="#202026" strokeWidth="1">
                {gridLines.majorX.map((x) => (
                  <line key={`cjx-${x}`} x1={x} y1={0} x2={x} y2={STAGE_HEIGHT} />
                ))}
                {gridLines.majorY.map((y) => (
                  <line key={`cjy-${y}`} x1={0} y1={y} x2={STAGE_WIDTH} y2={y} />
                ))}
              </g>

              <g className="fill-zinc-600 font-mono text-[9.5px] tabular-nums">
                {gridLines.majorX.map((x) => (
                  <text key={`clx-${x}`} x={x + 4} y={13}>
                    {x}
                  </text>
                ))}
                {gridLines.majorY.map((y) => (
                  <text key={`cly-${y}`} x={6} y={y - 4}>
                    {y}
                  </text>
                ))}
              </g>

              {/* Reference Straight Chord */}
              <line
                x1={pair.start.x}
                y1={pair.start.y}
                x2={pair.target.x}
                y2={pair.target.y}
                stroke="#27272a"
                strokeDasharray="4 4"
                strokeWidth="1"
              />

              {/* Live In-Progress Recording Trail */}
              {status === "recording" && livePreviewPoints.length >= 2 && (
                <path
                  d={buildPolylinePath(livePreviewPoints, 160)}
                  fill="none"
                  stroke="#818cf8"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}

              {/* Synthetic Baseline Overlays */}
              {captured &&
                baselines &&
                (["linear", "windmouse", "sigma-lognormal"] as ModelId[]).map(
                  (modelId) => {
                    if (!visibleSeries[modelId]) return null;
                    const reach = baselines[modelId];
                    const spec = MODEL_SPECS[modelId];
                    return (
                      <path
                        key={`cmp-${modelId}`}
                        d={buildPolylinePath(reach.samples, 220)}
                        fill="none"
                        stroke={spec.stroke}
                        strokeWidth={modelId === "sigma-lognormal" ? 2.0 : 1.5}
                        strokeDasharray={spec.dashArray}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeOpacity={modelId === "sigma-lognormal" ? 0.92 : 0.72}
                      />
                    );
                  }
                )}

              {/* Captured Human Path (Speed Heat or Crisp Neutral Stroke) */}
              {captured && visibleSeries.human && (
                <g>
                  {showSpeedHeat && humanHeatSegments.length > 0 ? (
                    <g data-testid="capture-speed-heat-trail">
                      {humanHeatSegments.map((seg, idx) => (
                        <line
                          key={`chs-${idx}`}
                          x1={seg.x1.toFixed(1)}
                          y1={seg.y1.toFixed(1)}
                          x2={seg.x2.toFixed(1)}
                          y2={seg.y2.toFixed(1)}
                          stroke={seg.color}
                          strokeWidth={2.8}
                          strokeLinecap="round"
                        />
                      ))}
                    </g>
                  ) : (
                    <path
                      d={buildPolylinePath(captured.samples, 240)}
                      fill="none"
                      stroke="#f4f4f5"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  )}
                </g>
              )}

              {/* Start Pad */}
              <g transform={`translate(${pair.start.x}, ${pair.start.y})`}>
                <circle
                  r={START_PAD_RADIUS}
                  fill={
                    status === "recording"
                      ? "rgba(99, 102, 241, 0.16)"
                      : "rgba(24, 24, 27, 0.85)"
                  }
                  stroke={status === "recording" ? "#818cf8" : "#52525b"}
                  strokeWidth={status === "recording" ? 1.75 : 1.4}
                />
                <circle r="3" fill="#a1a1aa" />
                <text
                  x="0"
                  y={START_PAD_RADIUS + 14}
                  textAnchor="middle"
                  className="fill-zinc-300 font-mono text-[10px] font-medium"
                >
                  START
                </text>
              </g>

              {/* Target Aperture (W=36px) */}
              <g transform={`translate(${pair.target.x}, ${pair.target.y})`}>
                <circle
                  r={TARGET_RADIUS}
                  fill={
                    status === "recording"
                      ? "rgba(99, 102, 241, 0.14)"
                      : "rgba(99, 102, 241, 0.06)"
                  }
                  stroke="#6366f1"
                  strokeOpacity={status === "recording" ? 0.95 : 0.65}
                  strokeWidth={status === "recording" ? 1.75 : 1.35}
                  strokeDasharray={status === "recording" ? undefined : "3 3"}
                />
                <line
                  x1={-TARGET_RADIUS - 5}
                  y1="0"
                  x2={TARGET_RADIUS + 5}
                  y2="0"
                  stroke="#52525b"
                  strokeWidth="0.9"
                />
                <line
                  x1="0"
                  y1={-TARGET_RADIUS - 5}
                  x2="0"
                  y2={TARGET_RADIUS + 5}
                  stroke="#52525b"
                  strokeWidth="0.9"
                />
                <circle r="2.2" fill="#e4e4e7" />
                <text
                  x="0"
                  y={-TARGET_RADIUS - 8}
                  textAnchor="middle"
                  className="fill-zinc-200 font-mono text-[10px] tabular-nums"
                >
                  TARGET · W={CAPTURE_TARGET_WIDTH}px
                </text>
              </g>
            </svg>

            {/* Subtle Ready-State Instruction Banner */}
            {status === "ready" && (
              <div className="pointer-events-none absolute right-3 bottom-3 left-3 flex items-center justify-between gap-3 rounded-md border border-zinc-800 bg-zinc-950/90 px-3 py-2 text-[11px] text-zinc-400">
                <span>
                  Move your cursor over <strong className="font-mono text-zinc-200">START</strong> and sweep smoothly into{" "}
                  <strong className="font-mono text-indigo-300">TARGET (W=36px)</strong> — or click{" "}
                  <strong className="text-zinc-200">Load Sample Human Hand</strong> above.
                </span>
                <span className="hidden shrink-0 font-mono text-[10px] text-zinc-500 sm:inline">
                  getCoalescedEvents() enabled
                </span>
              </div>
            )}
          </div>

          {/* Stage Footer: Speed Heat Legend + Model Legend */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-900/70 px-3.5 py-2">
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
              {showSpeedHeat && (
                <div
                  data-testid="capture-speed-heat-legend"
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
                    {captured
                      ? `${Math.round(captured.metrics.peakSpeedPxPerSec).toLocaleString()} px/s`
                      : "peak px/s"}
                  </span>
                </div>
              )}
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-3.5 rounded-full bg-indigo-400" />
                <span>Sigma-Lognormal v4</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-3.5 rounded-full bg-amber-500/80" />
                <span>WindMouse</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3.5 border-t border-dashed border-zinc-500" />
                <span>Linear Robot</span>
              </span>
            </div>

            <div className="font-mono text-[11px] text-zinc-500 tabular-nums">
              {captured
                ? `MT ${Math.round(captured.metrics.durationMs)} ms · ${captured.metrics.samplesPerFrame.toFixed(1)} samples/60Hz fr`
                : pair.label}
            </div>
          </div>
        </section>

        {/* Right Column: Overlaid v(t) Bell Curves + 0-100 Human-Likeness Scoreboard */}
        <aside className="flex flex-col gap-3 lg:col-span-4">
          {/* Overlaid Velocity Bell Curves */}
          <section className="rounded-lg border border-zinc-800 bg-zinc-900">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2">
              <div className="flex items-center gap-2">
                <Activity
                  className="size-3.5 text-indigo-400"
                  strokeWidth={1.75}
                />
                <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
                  Overlaid Velocity Curves v(t)
                </h2>
              </div>
              <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
                {captured ? `human t_peak ${captured.metrics.tPeak.toFixed(2)}` : "normalized [0..1]"}
              </span>
            </div>

            <div className="p-2.5">
              <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
                <svg
                  viewBox={`0 0 ${CHART_W} ${CHART_H}`}
                  className="block h-auto w-full"
                  role="img"
                  aria-label="Overlaid velocity bell curves comparing captured hand trajectory against Sigma-Lognormal v4, WindMouse, and Linear Robot"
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
                          strokeWidth="1"
                        />
                        <text
                          x={PAD_L - 6}
                          y={y + 3}
                          textAnchor="end"
                          className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                        >
                          {Math.round(maxChartSpeed * frac)}
                        </text>
                      </g>
                    );
                  })}

                  {/* Plamondon Human t_peak Band */}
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
                  />
                  <line
                    x1={bandX1}
                    y1={PAD_T}
                    x2={bandX1}
                    y2={PAD_T + PLOT_H}
                    stroke="rgba(129, 140, 248, 0.25)"
                    strokeDasharray="2 3"
                  />
                  <text
                    x={(bandX0 + bandX1) / 2}
                    y={13}
                    textAnchor="middle"
                    className="fill-indigo-400/80 font-mono text-[8.5px]"
                  >
                    human 0.28–0.50
                  </text>

                  {/* Curves */}
                  {entries
                    .slice()
                    .reverse()
                    .map((entry) => {
                      if (!visibleSeries[entry.key]) return null;
                      const d = buildVelocityCurvePath(
                        entry.samples,
                        entry.metrics.durationMs,
                        maxChartSpeed
                      );
                      return (
                        <path
                          key={`vc-${entry.key}`}
                          d={d}
                          fill="none"
                          stroke={entry.stroke}
                          strokeWidth={entry.key === "human" ? 2.25 : entry.key === "sigma-lognormal" ? 1.8 : 1.35}
                          strokeDasharray={entry.dashArray}
                          strokeOpacity={entry.key === "human" || entry.key === "sigma-lognormal" ? 1 : 0.72}
                        />
                      );
                    })}

                  {!captured && (
                    <text
                      x={PAD_L + PLOT_W / 2}
                      y={PAD_T + PLOT_H / 2 + 3}
                      textAnchor="middle"
                      className="fill-zinc-500 font-mono text-[10px]"
                    >
                      Complete a reach to compare velocity profiles
                    </text>
                  )}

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

          {/* 0-100 Human-Likeness Scoreboard */}
          <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3">
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <ShieldCheck
                  className="size-3.5 text-indigo-400"
                  strokeWidth={1.75}
                />
                <h2 className="text-xs font-semibold tracking-tight text-zinc-100">
                  Human-Likeness Score (0–100)
                </h2>
              </div>
              <span className="font-mono text-[10px] text-zinc-500">
                5 biomechanical checks
              </span>
            </div>

            {entries.length === 0 ? (
              <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-3 text-xs text-zinc-500">
                Record a reach or click{" "}
                <span className="font-medium text-zinc-300">
                  Load Sample Human Hand
                </span>{" "}
                to score your pointer kinematics side-by-side against{" "}
                <span className="text-indigo-300">Sigma-Lognormal v4</span>,{" "}
                <span className="text-zinc-300">WindMouse</span>, and{" "}
                <span className="text-zinc-400">Linear Robot</span>.
              </div>
            ) : (
              <div
                data-testid="capture-scoreboard"
                className="flex flex-col gap-2"
              >
                {entries.map((entry) => (
                  <div
                    key={entry.key}
                    data-testid={`score-card-${entry.key}`}
                    className="rounded-md border border-zinc-800/90 bg-zinc-950 px-2.5 py-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`size-2 rounded-full ${entry.dotClass}`}
                        />
                        <span className="text-xs font-medium text-zinc-100">
                          {entry.label}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-sm font-semibold text-zinc-100 tabular-nums">
                          {entry.score}/100
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${verdictPillClass(
                            entry.metrics.botRiskVerdict
                          )}`}
                        >
                          {entry.metrics.passCount}/5 ·{" "}
                          {entry.metrics.botRiskVerdict}
                        </span>
                      </div>
                    </div>

                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-zinc-900">
                      <div
                        className={`h-full rounded-full transition-all ${
                          entry.key === "human" ||
                          entry.key === "sigma-lognormal"
                            ? "bg-indigo-500"
                            : entry.key === "windmouse"
                              ? "bg-amber-500/70"
                              : "bg-zinc-600"
                        }`}
                        style={{ width: `${entry.score}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </aside>
      </div>

      {/* Full-Width Side-by-Side 5 Biomechanical Checks Matrix */}
      {entries.length > 0 && captured && (
        <section
          aria-label="Side-by-side biomechanical check comparison"
          className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2">
            <div className="flex items-center gap-2">
              {captured.metrics.botRiskVerdict === "Human-Like" ? (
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
                Side-by-Side Biomechanical Verification (Same Start &amp; Target Coordinates)
              </h2>
            </div>

            {captured.source === "live-mouse" &&
              captured.metrics.samplesPerFrame < 1.8 && (
                <span className="font-mono text-[10px] text-zinc-400">
                  Note: 60 Hz OS/trackpad input reports ~1.0 sample/frame; 125–1,000 Hz mice populate coalesced sub-samples.
                </span>
              )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800 bg-zinc-950/80 text-[11px] text-zinc-400">
                  <th className="px-3.5 py-2 font-medium">Biomechanical Check</th>
                  {entries.map((entry) => (
                    <th key={entry.key} className="px-3 py-2 font-medium">
                      <span className="inline-flex items-center gap-1.5 text-zinc-200">
                        <span
                          className={`size-1.5 rounded-full ${entry.dotClass}`}
                        />
                        <span>{entry.label}</span>
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70 font-mono text-[11px] tabular-nums">
                <tr>
                  <td className="px-3.5 py-2 font-sans text-zinc-300">
                    Asymmetric Bell (t_peak 0.28–0.50)
                  </td>
                  {entries.map((e) => (
                    <CheckCell
                      key={e.key}
                      passed={e.metrics.detectorChecks.asymmetricBell}
                      detail={`t_peak ${e.metrics.tPeak.toFixed(2)}`}
                    />
                  ))}
                </tr>
                <tr>
                  <td className="px-3.5 py-2 font-sans text-zinc-300">
                    2/3 Power Law (curvature braking)
                  </td>
                  {entries.map((e) => (
                    <CheckCell
                      key={e.key}
                      passed={e.metrics.detectorChecks.twoThirdsPowerLaw}
                      detail={`r ${e.metrics.powerLawCorr.toFixed(2)}`}
                    />
                  ))}
                </tr>
                <tr>
                  <td className="px-3.5 py-2 font-sans text-zinc-300">
                    Curvature Band (bow &amp; path ratio)
                  </td>
                  {entries.map((e) => (
                    <CheckCell
                      key={e.key}
                      passed={e.metrics.detectorChecks.curvatureBand}
                      detail={`${e.metrics.lateralBowPct.toFixed(1)}% · ${e.metrics.pathRatio.toFixed(3)}x`}
                    />
                  ))}
                </tr>
                <tr>
                  <td className="px-3.5 py-2 font-sans text-zinc-300">
                    Coalesced Sub-Samples (&gt;= 1.8/fr)
                  </td>
                  {entries.map((e) => (
                    <CheckCell
                      key={e.key}
                      passed={e.metrics.detectorChecks.coalescedSubSamples}
                      detail={`${e.metrics.samplesPerFrame.toFixed(1)}/fr (${e.metrics.sampleCount} pts)`}
                    />
                  ))}
                </tr>
                <tr>
                  <td className="px-3.5 py-2 font-sans text-zinc-300">
                    Non-Linear Variance &amp; 8–12 Hz Tremor
                  </td>
                  {entries.map((e) => (
                    <CheckCell
                      key={e.key}
                      passed={e.metrics.detectorChecks.nonLinearVariance}
                      detail={`CV ${e.metrics.velocityCv.toFixed(2)} · ${(e.metrics.tremorRatio * 100).toFixed(0)}%`}
                    />
                  ))}
                </tr>
                <tr className="bg-zinc-950/60">
                  <td className="px-3.5 py-2 font-sans font-medium text-zinc-200">
                    Peak Speed / Movement Time
                  </td>
                  {entries.map((e) => (
                    <td key={e.key} className="px-3 py-2 text-zinc-300">
                      {Math.round(e.metrics.peakSpeedPxPerSec).toLocaleString()} px/s ·{" "}
                      {Math.round(e.metrics.durationMs)} ms
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

interface CheckCellProps {
  passed: boolean;
  detail: string;
}

function CheckCell({ passed, detail }: CheckCellProps) {
  return (
    <td className="px-3 py-2">
      <div className="inline-flex items-center gap-1.5">
        {passed ? (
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
        <span className={passed ? "text-zinc-200" : "text-zinc-500"}>
          {detail}
        </span>
      </div>
    </td>
  );
}
