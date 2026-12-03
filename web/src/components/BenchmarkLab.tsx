import { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  CheckCircle2,
  Fingerprint,
  RefreshCw,
  ScatterChart,
  ShieldCheck,
} from "lucide-react";
import { fetchOrRunBenchmark } from "../engine/api";
import { runAdversarialBenchmark } from "../engine/kinematics";
import type {
  BenchmarkReport,
  ModelId,
  PollingRateHz,
} from "../engine/types";
import { MODEL_ORDER, MODEL_SPECS } from "../engine/types";

interface BenchmarkLabProps {
  useLiveApi: boolean;
  pollingRateHz: PollingRateHz;
  onChangePollingRate: (hz: PollingRateHz) => void;
}

const POLLING_RATES: PollingRateHz[] = [125, 500, 1000];
const BATCH_SIZES = [30, 60] as const;

const SCATTER_W = 440;
const SCATTER_H = 248;
const S_PAD_L = 46;
const S_PAD_R = 16;
const S_PAD_T = 18;
const S_PAD_B = 32;
const S_PLOT_W = SCATTER_W - S_PAD_L - S_PAD_R;
const S_PLOT_H = SCATTER_H - S_PAD_T - S_PAD_B;

const CLOUD_W = 440;
const CLOUD_H = 152;
const C_PAD_L = 46;
const C_PAD_R = 16;
const C_PAD_T = 14;
const C_PAD_B = 26;
const C_PLOT_W = CLOUD_W - C_PAD_L - C_PAD_R;
const C_PLOT_H = CLOUD_H - C_PAD_T - C_PAD_B;

export function BenchmarkLab({
  useLiveApi,
  pollingRateHz,
  onChangePollingRate,
}: BenchmarkLabProps) {
  const [reachesPerModel, setReachesPerModel] = useState<number>(30);
  const [seed, setSeed] = useState<number>(7331);
  const [isRunning, setIsRunning] = useState(false);
  const [report, setReport] = useState<BenchmarkReport>(() =>
    runAdversarialBenchmark(30, pollingRateHz, 7331)
  );

  const executeBatch = async (
    nextReaches: number,
    nextHz: PollingRateHz,
    nextSeed: number
  ): Promise<void> => {
    setIsRunning(true);
    try {
      const nextReport = await fetchOrRunBenchmark({
        reachesPerModel: nextReaches,
        pollingRateHz: nextHz,
        seed: nextSeed,
        useLiveApi,
      });
      setReport(nextReport);
    } finally {
      setIsRunning(false);
    }
  };

  const didMountRef = useRef(false);

  useEffect(() => {
    if (!didMountRef.current) {
      didMountRef.current = true;
      if (!useLiveApi) return;
    }
    void executeBatch(reachesPerModel, pollingRateHz, seed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pollingRateHz, reachesPerModel, seed, useLiveApi]);

  const human = report.summaries["sigma-lognormal"];
  const wind = report.summaries.windmouse;
  const linear = report.summaries.linear;

  // Scatter plot scaling
  const minId = 1.0;
  const maxId = 6.0;
  const maxMt = Math.max(
    800,
    Math.ceil(
      Math.max(...report.scatterPoints.map((p) => p.durationMs), 700) / 100
    ) * 100
  );

  const idToX = (id: number): number =>
    S_PAD_L + ((Math.min(maxId, Math.max(minId, id)) - minId) / (maxId - minId)) * S_PLOT_W;
  const mtToY = (mt: number): number =>
    S_PAD_T + S_PLOT_H - (Math.min(maxMt, Math.max(0, mt)) / maxMt) * S_PLOT_H;

  // Cloud plot scaling: X = t_peak [0, 1], Y = lateralBowPct [0, 20%]
  const tpToX = (tp: number): number => C_PAD_L + Math.min(1, Math.max(0, tp)) * C_PLOT_W;
  const bowToY = (bow: number): number =>
    C_PAD_T + C_PLOT_H - (Math.min(20, Math.max(0, bow)) / 20) * C_PLOT_H;

  const verdictBadge = (verdict: string): string => {
    if (verdict === "Human-Like") {
      return "border-indigo-500/35 bg-indigo-500/12 text-indigo-300";
    }
    if (verdict === "Borderline") {
      return "border-amber-500/30 bg-amber-500/10 text-amber-300/90";
    }
    return "border-zinc-700 bg-zinc-800/80 text-zinc-400";
  };

  const rows: Array<{
    metric: string;
    humanBand: string;
    linearVal: string;
    windVal: string;
    humanVal: string;
  }> = [
    {
      metric: "Path Ratio (mean ± SD)",
      humanBand: "1.01–1.24x",
      linearVal: `${linear.pathRatioMean.toFixed(3)} ± ${linear.pathRatioSd.toFixed(3)}`,
      windVal: `${wind.pathRatioMean.toFixed(3)} ± ${wind.pathRatioSd.toFixed(3)}`,
      humanVal: `${human.pathRatioMean.toFixed(3)} ± ${human.pathRatioSd.toFixed(3)}`,
    },
    {
      metric: "Peak Velocity Time (t_peak)",
      humanBand: "0.28–0.50",
      linearVal: `${linear.tPeakMean.toFixed(3)} ± ${linear.tPeakSd.toFixed(3)}`,
      windVal: `${wind.tPeakMean.toFixed(3)} ± ${wind.tPeakSd.toFixed(3)}`,
      humanVal: `${human.tPeakMean.toFixed(3)} ± ${human.tPeakSd.toFixed(3)}`,
    },
    {
      metric: "t_peak In-Band Rate",
      humanBand: ">= 90%",
      linearVal: `${linear.tPeakInBandPct.toFixed(0)}%`,
      windVal: `${wind.tPeakInBandPct.toFixed(0)}%`,
      humanVal: `${human.tPeakInBandPct.toFixed(0)}%`,
    },
    {
      metric: "Lateral Bow (% chord)",
      humanBand: "2.0–15.0%",
      linearVal: `${linear.lateralBowMeanPct.toFixed(1)}% ± ${linear.lateralBowSdPct.toFixed(1)}%`,
      windVal: `${wind.lateralBowMeanPct.toFixed(1)}% ± ${wind.lateralBowSdPct.toFixed(1)}%`,
      humanVal: `${human.lateralBowMeanPct.toFixed(1)}% ± ${human.lateralBowSdPct.toFixed(1)}%`,
    },
    {
      metric: "2/3 Power Law Pass Rate",
      humanBand: ">= 85%",
      linearVal: `${linear.powerLawPassPct.toFixed(0)}%`,
      windVal: `${wind.powerLawPassPct.toFixed(0)}%`,
      humanVal: `${human.powerLawPassPct.toFixed(0)}%`,
    },
    {
      metric: "Coalesced Sub-Samples / Frame",
      humanBand: ">= 2.0 / fr",
      linearVal: `${linear.samplesPerFrameMean.toFixed(1)} / fr`,
      windVal: `${wind.samplesPerFrameMean.toFixed(1)} / fr`,
      humanVal: `${human.samplesPerFrameMean.toFixed(1)} / fr`,
    },
    {
      metric: "Fitts's Law R² (ID vs MT)",
      humanBand: ">= 0.85",
      linearVal: linear.fitts.rSquared.toFixed(3),
      windVal: wind.fitts.rSquared.toFixed(3),
      humanVal: human.fitts.rSquared.toFixed(3),
    },
    {
      metric: "Fitts Throughput (bits/s)",
      humanBand: "4.5–9.0 b/s",
      linearVal: `${linear.fitts.throughputBitsPerSec.toFixed(2)} b/s`,
      windVal: `${wind.fitts.throughputBitsPerSec.toFixed(2)} b/s`,
      humanVal: `${human.fitts.throughputBitsPerSec.toFixed(2)} b/s`,
    },
    {
      metric: "Non-Linkability Dispersion",
      humanBand: ">= 70 / 100",
      linearVal: `${linear.nonLinkabilityScore} / 100`,
      windVal: `${wind.nonLinkabilityScore} / 100`,
      humanVal: `${human.nonLinkabilityScore} / 100`,
    },
    {
      metric: "Mean Detector Checks",
      humanBand: "5.0 / 5",
      linearVal: `${linear.meanDetectorPasses.toFixed(1)} / 5`,
      windVal: `${wind.meanDetectorPasses.toFixed(1)} / 5`,
      humanVal: `${human.meanDetectorPasses.toFixed(1)} / 5`,
    },
  ];

  return (
    <div className="flex flex-col gap-4">
      {/* Top Benchmark Control Bar */}
      <section className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-800 bg-zinc-900 px-3.5 py-2.5">
        <div className="flex items-center gap-2.5">
          <BarChart3 className="size-4 text-indigo-400" strokeWidth={1.75} />
          <div>
            <h2 className="text-xs font-semibold text-zinc-100">
              Adversarial Benchmark & Population Non-Linkability
            </h2>
            <p className="text-[11px] text-zinc-400">
              Stratified ISO Fitts reaches across varied distances (85–675 px), angles, and target apertures (16–58 px).
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-[10px] text-zinc-400 tabular-nums">
            {report.source === "python-api"
              ? "Live Python /api/benchmark"
              : "In-Browser Deterministic Batch"}{" "}
            · seed {report.seed}
          </span>

          {/* Batch Size */}
          <div className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5">
            {BATCH_SIZES.map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => setReachesPerModel(n)}
                className={`rounded px-2 py-1 font-mono text-[11px] tabular-nums transition-colors ${
                  reachesPerModel === n
                    ? "bg-zinc-800 text-zinc-100"
                    : "text-zinc-500 hover:text-zinc-300"
                }`}
              >
                {n} Reaches
              </button>
            ))}
          </div>

          {/* Polling Rate */}
          <div className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5">
            {POLLING_RATES.map((hz) => (
              <button
                key={hz}
                type="button"
                onClick={() => onChangePollingRate(hz)}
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

          <button
            type="button"
            disabled={isRunning}
            onClick={() => setSeed((s) => s + 101)}
            className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/50 bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-indigo-400 active:scale-[0.96] disabled:opacity-60"
          >
            <RefreshCw
              className={`size-3.5 ${isRunning ? "animate-spin" : ""}`}
              strokeWidth={1.75}
            />
            <span>Run Fresh Batch</span>
          </button>
        </div>
      </section>

      {/* 4 Summary KPI Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <KpiCard
          icon={BarChart3}
          label="Total Reaches Evaluated"
          value={`${report.scatterPoints.length}`}
          sub={`${report.reachesPerModel} per model · ${report.pollingRateHz} Hz HID`}
        />
        <KpiCard
          icon={ShieldCheck}
          label="Sigma-Lognormal Pass Rate"
          value={`${human.fullPassRatePct.toFixed(0)}%`}
          sub={`${human.meanDetectorPasses.toFixed(2)} / 5 checks (Linear ${linear.meanDetectorPasses.toFixed(1)})`}
          highlight
        />
        <KpiCard
          icon={ScatterChart}
          label="Fitts's Law R² (Human v4)"
          value={human.fitts.rSquared.toFixed(3)}
          sub={`slope ${human.fitts.slopeMsPerBit.toFixed(0)} ms/bit · TP ${human.fitts.throughputBitsPerSec.toFixed(1)} b/s`}
          highlight
        />
        <KpiCard
          icon={Fingerprint}
          label="Population Non-Linkability"
          value={`${human.nonLinkabilityScore} / 100`}
          sub={`vs Linear ${linear.nonLinkabilityScore} / 100 (zero entropy)`}
        />
      </div>

      {/* Main 2-Column Benchmark View */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Side-by-Side Comparison Table */}
        <section className="overflow-hidden rounded-lg border border-zinc-800 bg-zinc-900 lg:col-span-7">
          <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
            <h3 className="text-xs font-semibold text-zinc-100">
              Side-by-Side Kinematic Model Evaluation ({report.reachesPerModel} Reaches / Model)
            </h3>
            <span className="font-mono text-[10px] text-zinc-500">
              identical task coordinates
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800 bg-zinc-950/90 text-[10px] font-semibold tracking-wider text-zinc-400 uppercase">
                  <th className="px-3.5 py-2.5">Biomechanical Metric</th>
                  <th className="px-2.5 py-2.5 font-mono">Human Band</th>
                  <th className="px-2.5 py-2.5 text-right text-zinc-500">
                    Linear Robot
                  </th>
                  <th className="px-2.5 py-2.5 text-right text-amber-400/80">
                    WindMouse
                  </th>
                  <th className="bg-indigo-500/[0.06] px-3.5 py-2.5 text-right text-indigo-300">
                    Sigma-Lognormal v4
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/80 font-mono text-[11px] tabular-nums">
                {rows.map((row) => (
                  <tr
                    key={row.metric}
                    className="transition-colors hover:bg-zinc-800/30"
                  >
                    <td className="px-3.5 py-2 font-sans text-xs font-medium text-zinc-200">
                      {row.metric}
                    </td>
                    <td className="px-2.5 py-2 text-zinc-500">{row.humanBand}</td>
                    <td className="px-2.5 py-2 text-right text-zinc-400">
                      {row.linearVal}
                    </td>
                    <td className="px-2.5 py-2 text-right text-amber-300/80">
                      {row.windVal}
                    </td>
                    <td className="bg-indigo-500/[0.05] px-3.5 py-2 text-right font-semibold text-zinc-100">
                      {row.humanVal}
                    </td>
                  </tr>
                ))}

                {/* Verdict Row */}
                <tr className="bg-zinc-950/60">
                  <td className="px-3.5 py-2.5 font-sans text-xs font-semibold text-zinc-100">
                    Detector Verdict
                  </td>
                  <td className="px-2.5 py-2.5 text-[10px] text-zinc-500">
                    target pass
                  </td>
                  <td className="px-2.5 py-2.5 text-right">
                    <span
                      className={`inline-block rounded border px-1.5 py-0.5 text-[10px] ${verdictBadge(
                        linear.verdict
                      )}`}
                    >
                      {linear.verdict}
                    </span>
                  </td>
                  <td className="px-2.5 py-2.5 text-right">
                    <span
                      className={`inline-block rounded border px-1.5 py-0.5 text-[10px] ${verdictBadge(
                        wind.verdict
                      )}`}
                    >
                      {wind.verdict}
                    </span>
                  </td>
                  <td className="bg-indigo-500/[0.06] px-3.5 py-2.5 text-right">
                    <span
                      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-semibold ${verdictBadge(
                        human.verdict
                      )}`}
                    >
                      <CheckCircle2 className="size-3 text-indigo-400" strokeWidth={2} />
                      {human.verdict}
                    </span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        {/* Right: Fitts's Law Scatter + Non-Linkability Cloud */}
        <div className="flex flex-col gap-4 lg:col-span-5">
          {/* Fitts's Law ID vs MT Scatter Plot */}
          <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-zinc-100">
                  Fitts&apos;s Law Linearity (ID vs MT)
                </h3>
                <p className="font-mono text-[10px] text-zinc-500">
                  MT = a + b · log2(D / W + 1)
                </p>
              </div>
              <div className="flex flex-col items-end font-mono text-[10px] tabular-nums">
                <span className="text-indigo-300">
                  v4 R² = {human.fitts.rSquared.toFixed(3)}
                </span>
                <span className="text-zinc-500">
                  LIN R² = {linear.fitts.rSquared.toFixed(3)} · WM R² ={" "}
                  {wind.fitts.rSquared.toFixed(3)}
                </span>
              </div>
            </div>

            <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
              <svg
                viewBox={`0 0 ${SCATTER_W} ${SCATTER_H}`}
                className="block h-auto w-full"
                role="img"
                aria-label="Fitts's Law scatter plot of Index of Difficulty versus Movement Time"
              >
                {/* Horizontal MT gridlines */}
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const mt = Math.round(maxMt * f);
                  const y = mtToY(mt);
                  return (
                    <g key={`mt-${f}`}>
                      <line
                        x1={S_PAD_L}
                        y1={y}
                        x2={SCATTER_W - S_PAD_R}
                        y2={y}
                        stroke="#19191e"
                        strokeWidth="1"
                      />
                      <text
                        x={S_PAD_L - 6}
                        y={y + 3}
                        textAnchor="end"
                        className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                      >
                        {mt}
                      </text>
                    </g>
                  );
                })}

                {/* Vertical ID gridlines */}
                {[1, 2, 3, 4, 5, 6].map((idTick) => {
                  const x = idToX(idTick);
                  return (
                    <g key={`id-${idTick}`}>
                      <line
                        x1={x}
                        y1={S_PAD_T}
                        x2={x}
                        y2={S_PAD_T + S_PLOT_H}
                        stroke="#19191e"
                        strokeWidth="1"
                      />
                      <text
                        x={x}
                        y={SCATTER_H - 12}
                        textAnchor="middle"
                        className="fill-zinc-500 font-mono text-[9px] tabular-nums"
                      >
                        {idTick.toFixed(0)}
                      </text>
                    </g>
                  );
                })}

                {/* OLS Regression Lines for all 3 models */}
                {(["linear", "windmouse", "sigma-lognormal"] as ModelId[]).map(
                  (modelId) => {
                    const reg = report.summaries[modelId].fitts;
                    const spec = MODEL_SPECS[modelId];
                    const x1 = idToX(1.5);
                    const y1 = mtToY(reg.interceptMs + reg.slopeMsPerBit * 1.5);
                    const x2 = idToX(5.7);
                    const y2 = mtToY(reg.interceptMs + reg.slopeMsPerBit * 5.7);
                    return (
                      <line
                        key={`reg-${modelId}`}
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={spec.stroke}
                        strokeWidth={modelId === "sigma-lognormal" ? 2 : 1.25}
                        strokeDasharray={spec.dashArray}
                        strokeOpacity={modelId === "sigma-lognormal" ? 0.95 : 0.6}
                      />
                    );
                  }
                )}

                {/* Scatter Data Points */}
                {report.scatterPoints.map((pt) => {
                  const cx = idToX(pt.fittsIdBits);
                  const cy = mtToY(pt.durationMs);
                  const spec = MODEL_SPECS[pt.model];
                  if (pt.model === "linear") {
                    return (
                      <rect
                        key={`${pt.model}-${pt.reachIndex}`}
                        x={cx - 2.3}
                        y={cy - 2.3}
                        width={4.6}
                        height={4.6}
                        fill={spec.stroke}
                        fillOpacity="0.65"
                      />
                    );
                  }
                  if (pt.model === "windmouse") {
                    return (
                      <polygon
                        key={`${pt.model}-${pt.reachIndex}`}
                        points={`${cx},${cy - 3.2} ${cx + 3.2},${cy} ${cx},${cy + 3.2} ${cx - 3.2},${cy}`}
                        fill={spec.stroke}
                        fillOpacity="0.68"
                      />
                    );
                  }
                  return (
                    <circle
                      key={`${pt.model}-${pt.reachIndex}`}
                      cx={cx}
                      cy={cy}
                      r={3.1}
                      fill={spec.stroke}
                      fillOpacity="0.85"
                      stroke="#09090b"
                      strokeWidth="0.6"
                    />
                  );
                })}

                <text
                  x={S_PAD_L - 6}
                  y={S_PAD_T - 5}
                  textAnchor="end"
                  className="fill-zinc-500 font-mono text-[8.5px]"
                >
                  MT (ms)
                </text>
                <text
                  x={S_PAD_L + S_PLOT_W / 2}
                  y={SCATTER_H - 2}
                  textAnchor="middle"
                  className="fill-zinc-500 font-mono text-[8.5px]"
                >
                  Fitts Index of Difficulty · ID (bits)
                </text>
              </svg>
            </div>
          </section>

          {/* Population Non-Linkability Dispersion Cloud */}
          <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3">
            <div className="mb-2 flex items-center justify-between">
              <div>
                <h3 className="text-xs font-semibold text-zinc-100">
                  Trial Non-Linkability Cloud (t_peak vs Bow %)
                </h3>
                <p className="text-[10px] text-zinc-500">
                  Human reaches vary stochastically inside the shaded physiological zone instead of collapsing to a template.
                </p>
              </div>
            </div>

            <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
              <svg
                viewBox={`0 0 ${CLOUD_W} ${CLOUD_H}`}
                className="block h-auto w-full"
                role="img"
                aria-label="Population non-linkability scatter of t_peak versus lateral bow percent"
              >
                {/* Physiological Human Acceptance Box: t_peak [0.28, 0.50], Bow [2%, 15%] */}
                <rect
                  x={tpToX(0.28)}
                  y={bowToY(15)}
                  width={tpToX(0.5) - tpToX(0.28)}
                  height={bowToY(2) - bowToY(15)}
                  fill="rgba(99, 102, 241, 0.09)"
                  stroke="rgba(129, 140, 248, 0.35)"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />

                {[0, 5, 10, 15, 20].map((b) => {
                  const y = bowToY(b);
                  return (
                    <g key={`bow-${b}`}>
                      <line
                        x1={C_PAD_L}
                        y1={y}
                        x2={CLOUD_W - C_PAD_R}
                        y2={y}
                        stroke="#19191e"
                        strokeWidth="1"
                      />
                      <text
                        x={C_PAD_L - 6}
                        y={y + 3}
                        textAnchor="end"
                        className="fill-zinc-500 font-mono text-[8.5px] tabular-nums"
                      >
                        {b}%
                      </text>
                    </g>
                  );
                })}

                {[0, 0.25, 0.5, 0.75, 1].map((tp) => {
                  const x = tpToX(tp);
                  return (
                    <text
                      key={`tp-${tp}`}
                      x={x}
                      y={CLOUD_H - 9}
                      textAnchor="middle"
                      className="fill-zinc-500 font-mono text-[8.5px] tabular-nums"
                    >
                      {tp.toFixed(2)}
                    </text>
                  );
                })}

                {MODEL_ORDER.slice()
                  .reverse()
                  .map((modelId) =>
                    report.scatterPoints
                      .filter((p) => p.model === modelId)
                      .map((pt) => (
                        <circle
                          key={`cl-${modelId}-${pt.reachIndex}`}
                          cx={tpToX(pt.tPeak)}
                          cy={bowToY(pt.lateralBowPct)}
                          r={modelId === "sigma-lognormal" ? 3 : 2.4}
                          fill={MODEL_SPECS[modelId].stroke}
                          fillOpacity={modelId === "sigma-lognormal" ? 0.85 : 0.65}
                        />
                      ))
                  )}

                <text
                  x={tpToX(0.39)}
                  y={bowToY(15) + 10}
                  textAnchor="middle"
                  className="fill-indigo-300/80 font-mono text-[8px]"
                >
                  human zone
                </text>
              </svg>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

interface KpiCardProps {
  icon: typeof BarChart3;
  label: string;
  value: string;
  sub: string;
  highlight?: boolean;
}

function KpiCard({ icon: Icon, label, value, sub, highlight }: KpiCardProps) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900 px-3.5 py-3">
      <div className="flex items-center justify-between text-zinc-500">
        <span className="text-[10px] font-semibold tracking-wider uppercase">
          {label}
        </span>
        <Icon
          className={`size-3.5 ${highlight ? "text-indigo-400" : "text-zinc-500"}`}
          strokeWidth={1.75}
        />
      </div>
      <div
        className={`mt-1.5 font-mono text-xl font-semibold tracking-tight tabular-nums ${
          highlight ? "text-indigo-300" : "text-zinc-100"
        }`}
      >
        {value}
      </div>
      <div className="mt-1 truncate font-mono text-[10px] text-zinc-500 tabular-nums">
        {sub}
      </div>
    </div>
  );
}
