import { createRng } from "./prng";
import { simulateReach } from "./kinematics";
import type {
  BenchmarkReport,
  BotRiskVerdict,
  FittsScatterPoint,
  ModelBenchmarkSummary,
  ModelId,
  Point2D,
  PollingRateHz,
  RegressionStats,
} from "./types";
import { MODEL_ORDER, STAGE_HEIGHT, STAGE_WIDTH } from "./types";

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  const m = mean(values);
  const v = values.reduce((acc, x) => acc + (x - m) ** 2, 0) / values.length;
  return Math.sqrt(v);
}

/**
 * Ordinary least-squares regression for Fitts's Law: MT = intercept + slope * ID
 */
export function computeLinearRegression(
  ids: number[],
  mts: number[]
): RegressionStats {
  const n = Math.min(ids.length, mts.length);
  if (n < 2) {
    return {
      slopeMsPerBit: 0,
      interceptMs: 0,
      rSquared: 0,
      throughputBitsPerSec: 0,
    };
  }

  const mx = mean(ids);
  const my = mean(mts);
  let sxx = 0;
  let sxy = 0;
  let syy = 0;

  for (let i = 0; i < n; i += 1) {
    const dx = ids[i] - mx;
    const dy = mts[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }

  const slopeMsPerBit = sxx > 1e-12 ? sxy / sxx : 0;
  const interceptMs = my - slopeMsPerBit * mx;
  const rSquared =
    sxx > 1e-12 && syy > 1e-12 ? (sxy * sxy) / (sxx * syy) : 0;

  const throughputBitsPerSec =
    my > 1 ? (mx / my) * 1000 : 0;

  return {
    slopeMsPerBit,
    interceptMs,
    rSquared,
    throughputBitsPerSec,
  };
}

interface ReachTask {
  start: Point2D;
  target: Point2D;
  targetWidthPx: number;
  seed: number;
}

function generateStratifiedTasks(
  count: number,
  baseSeed: number
): ReachTask[] {
  const rng = createRng(baseSeed ^ 0x94d049bb);
  const widths = [16, 22, 30, 42, 58];
  const tasks: ReachTask[] = [];
  const margin = 46;

  for (let i = 0; i < count; i += 1) {
    // Stratify across short, medium, and long reaches spanning ID ~1.8 to 5.6 bits
    const frac = (i + rng.range(0.15, 0.85)) / count;
    const targetDist = 85 + frac * 590;
    const angle = rng.range(0, Math.PI * 2);

    const cx = STAGE_WIDTH / 2 + rng.range(-120, 120);
    const cy = STAGE_HEIGHT / 2 + rng.range(-70, 70);

    const halfDx = (Math.cos(angle) * targetDist) / 2;
    const halfDy = (Math.sin(angle) * targetDist) / 2;

    const start: Point2D = {
      x: Math.min(STAGE_WIDTH - margin, Math.max(margin, cx - halfDx)),
      y: Math.min(STAGE_HEIGHT - margin, Math.max(margin, cy - halfDy)),
    };
    const target: Point2D = {
      x: Math.min(STAGE_WIDTH - margin, Math.max(margin, cx + halfDx)),
      y: Math.min(STAGE_HEIGHT - margin, Math.max(margin, cy + halfDy)),
    };

    const targetWidthPx = widths[i % widths.length];
    tasks.push({
      start,
      target,
      targetWidthPx,
      seed: baseSeed + i * 97 + 13,
    });
  }

  return tasks;
}

/**
 * Runs a full multi-reach adversarial benchmark across Linear Robot, WindMouse,
 * and Sigma-Lognormal v4 using identical stratified Fitts tasks.
 */
export function runAdversarialBenchmark(
  reachesPerModel = 30,
  pollingRateHz: PollingRateHz = 500,
  seed = 7331
): BenchmarkReport {
  const tasks = generateStratifiedTasks(reachesPerModel, seed);
  const scatterPoints: FittsScatterPoint[] = [];

  const summaries = {} as Record<ModelId, ModelBenchmarkSummary>;

  for (const model of MODEL_ORDER) {
    const pathRatios: number[] = [];
    const tPeaks: number[] = [];
    const bowPcts: number[] = [];
    const signedBows: number[] = [];
    const samplesPerFrames: number[] = [];
    const passCounts: number[] = [];
    const ids: number[] = [];
    const mts: number[] = [];
    let tPeakInBand = 0;
    let powerLawPass = 0;
    let coalescedPass = 0;
    let fullPass = 0;

    tasks.forEach((task, index) => {
      const reach = simulateReach(
        model,
        task.start,
        task.target,
        task.targetWidthPx,
        pollingRateHz,
        task.seed
      );
      const m = reach.metrics;

      pathRatios.push(m.pathRatio);
      tPeaks.push(m.tPeak);
      bowPcts.push(m.lateralBowPct);
      signedBows.push(m.lateralBowPx / Math.max(1, m.distancePx));
      samplesPerFrames.push(m.samplesPerFrame);
      passCounts.push(m.passCount);
      ids.push(m.fittsIdBits);
      mts.push(m.durationMs);

      if (m.tPeak >= 0.28 && m.tPeak <= 0.50) tPeakInBand += 1;
      if (m.detectorChecks.twoThirdsPowerLaw) powerLawPass += 1;
      if (m.detectorChecks.coalescedSubSamples) coalescedPass += 1;
      if (m.passCount >= 4) fullPass += 1;

      scatterPoints.push({
        model,
        reachIndex: index,
        fittsIdBits: Number(m.fittsIdBits.toFixed(3)),
        durationMs: Number(m.durationMs.toFixed(1)),
        distancePx: Number(m.distancePx.toFixed(1)),
        targetWidthPx: task.targetWidthPx,
        pathRatio: Number(m.pathRatio.toFixed(4)),
        tPeak: Number(m.tPeak.toFixed(3)),
        lateralBowPct: Number(m.lateralBowPct.toFixed(2)),
      });
    });

    const fitts = computeLinearRegression(ids, mts);
    const meanPasses = mean(passCounts);

    // Population non-linkability score: measures multi-axis inter-trial dispersion
    // (bow direction & magnitude spread + tPeak dispersion + path ratio diversity)
    // penalized if detector realism fails (a noisy synthetic walk is not human non-linkable).
    const bowDispersion = Math.min(1, stdDev(signedBows) / 0.065);
    const tPeakDispersion = Math.min(1, stdDev(tPeaks) / 0.025);
    const ratioDispersion = Math.min(1, stdDev(pathRatios) / 0.018);
    const realismFactor = Math.min(1, meanPasses / 4.2);
    const nonLinkabilityScore = Math.round(
      (0.42 * bowDispersion + 0.33 * tPeakDispersion + 0.25 * ratioDispersion) *
        (0.25 + 0.75 * realismFactor) *
        100
    );

    let verdict: BotRiskVerdict = "Synthetic Flag";
    if (meanPasses >= 4.0) {
      verdict = "Human-Like";
    } else if (meanPasses >= 2.0) {
      verdict = "Borderline";
    }

    summaries[model] = {
      model,
      reachCount: tasks.length,
      pathRatioMean: mean(pathRatios),
      pathRatioSd: stdDev(pathRatios),
      tPeakMean: mean(tPeaks),
      tPeakSd: stdDev(tPeaks),
      tPeakInBandPct: (tPeakInBand / tasks.length) * 100,
      lateralBowMeanPct: mean(bowPcts),
      lateralBowSdPct: stdDev(bowPcts),
      powerLawPassPct: (powerLawPass / tasks.length) * 100,
      coalescedPassPct: (coalescedPass / tasks.length) * 100,
      samplesPerFrameMean: mean(samplesPerFrames),
      meanDetectorPasses: meanPasses,
      fullPassRatePct: (fullPass / tasks.length) * 100,
      nonLinkabilityScore,
      fitts,
      verdict,
    };
  }

  return {
    seed,
    pollingRateHz,
    reachesPerModel,
    source: "browser",
    summaries,
    scatterPoints,
  };
}
