import { clamp, createRng } from "./prng";
import type {
  BotRiskVerdict,
  CapturedReachEvaluation,
  CustomEngineParams,
  DetectorChecks,
  EnginePreset,
  GoldenSamplesPayload,
  ModelId,
  Point2D,
  PollingRateHz,
  RawPointerSample,
  ReachBundle,
  SimulatedReach,
  SpeedHeatSegment,
  TrajectoryMetrics,
  TrajectorySample,
} from "./types";
import { DEFAULT_TARGET_WIDTH, STAGE_HEIGHT, STAGE_WIDTH } from "./types";

export * from "./types";
export { computeKeystrokeMetrics, simulateHumanTyping } from "./keystrokes";
export {
  computeLinearRegression,
  runAdversarialBenchmark,
} from "./benchmark";

const FRAME_MS_60HZ = 1000 / 60;

// Optional build-time discovery of src/data/golden-samples.json (never fails if absent)
const goldenModules = import.meta.glob<{ default: GoldenSamplesPayload }>(
  "../data/golden-samples.json",
  { eager: true }
);

export function loadOptionalGoldenSamples(): GoldenSamplesPayload | null {
  const keys = Object.keys(goldenModules);
  if (keys.length === 0) return null;
  const mod = goldenModules[keys[0]];
  return mod?.default ?? null;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function lognormalPdf(tau: number, mu: number, sigma: number): number {
  if (tau <= 1e-6) return 0;
  const z = (Math.log(tau) - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (tau * sigma * Math.sqrt(2 * Math.PI));
}

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 5) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i += 1) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;

  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i += 1) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const denom = Math.sqrt(dx2 * dy2);
  return denom > 1e-12 ? num / denom : 0;
}

interface RawPointSample {
  x: number;
  y: number;
  t: number;
}

/**
 * Enriches raw (x, y, t) samples with window-smoothed velocity derivatives,
 * macro path curvature, and 60 Hz browser coalescing tags.
 */
export function populateKinematics(
  rawSamples: RawPointSample[]
): TrajectorySample[] {
  const n = rawSamples.length;
  if (n === 0) return [];
  if (n === 1) {
    return [
      {
        x: rawSamples[0].x,
        y: rawSamples[0].y,
        t: rawSamples[0].t,
        vx: 0,
        vy: 0,
        speed: 0,
        curvature: 0,
        coalescedFrame: 0,
        isCoalescedSubsample: false,
      },
    ];
  }

  const avgDt =
    (rawSamples[n - 1].t - rawSamples[0].t) / Math.max(1, n - 1);
  // Centered window ~12 ms for smooth derivative across 125 / 500 / 1000 Hz
  const velHalfWin = Math.max(1, Math.min(8, Math.round(6 / Math.max(avgDt, 0.5))));
  // Macro curvature window ~24 ms to capture geometry rather than sub-pixel tremor
  const curvHalfWin = Math.max(2, Math.min(18, Math.round(14 / Math.max(avgDt, 0.5))));

  // Mild position smoothing for macro curvature estimation
  const smoothX = new Float64Array(n);
  const smoothY = new Float64Array(n);
  const posHalfWin = Math.max(1, Math.min(12, Math.round(8 / Math.max(avgDt, 0.5))));
  for (let i = 0; i < n; i += 1) {
    const lo = Math.max(0, i - posHalfWin);
    const hi = Math.min(n - 1, i + posHalfWin);
    let sx = 0;
    let sy = 0;
    const count = hi - lo + 1;
    for (let j = lo; j <= hi; j += 1) {
      sx += rawSamples[j].x;
      sy += rawSamples[j].y;
    }
    smoothX[i] = sx / count;
    smoothY[i] = sy / count;
  }

  const samples: TrajectorySample[] = new Array(n);

  for (let i = 0; i < n; i += 1) {
    const lo = Math.max(0, i - velHalfWin);
    const hi = Math.min(n - 1, i + velHalfWin);
    const dtSec = (rawSamples[hi].t - rawSamples[lo].t) / 1000;
    const vx = dtSec > 1e-6 ? (rawSamples[hi].x - rawSamples[lo].x) / dtSec : 0;
    const vy = dtSec > 1e-6 ? (rawSamples[hi].y - rawSamples[lo].y) / dtSec : 0;
    const speed = Math.hypot(vx, vy);

    // Menger / 3-point geometric curvature on smoothed curve
    const prevIdx = Math.max(0, i - curvHalfWin);
    const nextIdx = Math.min(n - 1, i + curvHalfWin);
    let curvature = 0;
    if (prevIdx < i && i < nextIdx) {
      const x1 = smoothX[prevIdx];
      const y1 = smoothY[prevIdx];
      const x2 = smoothX[i];
      const y2 = smoothY[i];
      const x3 = smoothX[nextIdx];
      const y3 = smoothY[nextIdx];
      const a = Math.hypot(x2 - x1, y2 - y1);
      const b = Math.hypot(x3 - x2, y3 - y2);
      const c = Math.hypot(x3 - x1, y3 - y1);
      const area2 = Math.abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
      const denom = a * b * c;
      if (denom > 1e-6) {
        curvature = (2 * area2) / denom;
      }
    }

    const coalescedFrame = Math.floor(rawSamples[i].t / FRAME_MS_60HZ);
    samples[i] = {
      x: rawSamples[i].x,
      y: rawSamples[i].y,
      t: rawSamples[i].t,
      vx,
      vy,
      speed,
      curvature,
      coalescedFrame,
      isCoalescedSubsample: false,
    };
  }

  // Mark intra-frame coalesced sub-samples: last sample in each 60 Hz frame is frame-end event
  for (let i = 0; i < n - 1; i += 1) {
    if (samples[i].coalescedFrame === samples[i + 1].coalescedFrame) {
      samples[i].isCoalescedSubsample = true;
    }
  }

  return samples;
}

/**
 * Estimates fraction of high-frequency perpendicular residual energy
 * inside the physiological 8-12 Hz micro-tremor band using non-uniform DFT.
 */
function computeTremorBandRatio(
  samples: TrajectorySample[],
  start: Point2D,
  target: Point2D
): number {
  const n = samples.length;
  if (n < 16) return 0;

  const dx = target.x - start.x;
  const dy = target.y - start.y;
  const dist = Math.hypot(dx, dy) || 1;
  const nx = -dy / dist;
  const ny = dx / dist;

  // Project trajectory onto perpendicular axis
  const perp = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    perp[i] = (samples[i].x - start.x) * nx + (samples[i].y - start.y) * ny;
  }

  // Zero-phase Gaussian smooth (sigma = 24 ms) removes voluntary bow (< 4 Hz)
  // while preserving 8-12 Hz physiological tremor energy cleanly.
  const durationMs = samples[n - 1].t - samples[0].t;
  if (durationMs < 120) return 0;
  const sigmaMs = 24;
  const twoSigmaSq = 2 * sigmaMs * sigmaMs;

  const residual = new Float64Array(n);
  let rmsSum = 0;
  for (let i = 0; i < n; i += 1) {
    const ti = samples[i].t;
    let num = 0;
    let den = 0;
    for (let j = i; j >= 0; j -= 1) {
      const dt = ti - samples[j].t;
      if (dt > sigmaMs * 3) break;
      const w = Math.exp(-(dt * dt) / twoSigmaSq);
      num += perp[j] * w;
      den += w;
    }
    for (let j = i + 1; j < n; j += 1) {
      const dt = samples[j].t - ti;
      if (dt > sigmaMs * 3) break;
      const w = Math.exp(-(dt * dt) / twoSigmaSq);
      num += perp[j] * w;
      den += w;
    }
    const r = perp[i] - (den > 0 ? num / den : perp[i]);
    residual[i] = r;
    rmsSum += r * r;
  }

  const rms = Math.sqrt(rmsSum / n);
  if (rms < 0.03) return 0;

  // Non-uniform DFT power across 6..28 Hz (0.5 Hz resolution)
  let bandPower = 0;
  let totalPower = 0;
  for (let freq = 6.0; freq <= 28.0; freq += 0.5) {
    let re = 0;
    let im = 0;
    const omega = 2 * Math.PI * freq;
    for (let i = 0; i < n; i += 1) {
      const tSec = samples[i].t / 1000;
      const angle = omega * tSec;
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
      const val = residual[i] * hann;
      re += val * Math.cos(angle);
      im -= val * Math.sin(angle);
    }
    const power = re * re + im * im;
    totalPower += power;
    if (freq >= 8.0 && freq <= 12.5) {
      bandPower += power;
    }
  }

  return totalPower > 1e-12 ? clamp(bandPower / totalPower, 0, 1) : 0;
}

export function computeTrajectoryMetrics(
  samples: TrajectorySample[],
  start: Point2D,
  target: Point2D,
  targetWidthPx: number,
  pollingRateHz: PollingRateHz
): TrajectoryMetrics {
  const distancePx = Math.hypot(target.x - start.x, target.y - start.y);
  const safeDist = Math.max(1, distancePx);
  const ux = (target.x - start.x) / safeDist;
  const uy = (target.y - start.y) / safeDist;
  const nx = -uy;
  const ny = ux;

  const fittsIdBits = Math.log2(distancePx / Math.max(4, targetWidthPx) + 1);

  if (samples.length < 2) {
    const emptyChecks: DetectorChecks = {
      asymmetricBell: false,
      twoThirdsPowerLaw: false,
      curvatureBand: false,
      coalescedSubSamples: false,
      nonLinearVariance: false,
    };
    return {
      distancePx,
      pathLengthPx: 0,
      pathRatio: 1,
      durationMs: 0,
      tPeak: 0,
      peakSpeedPxPerSec: 0,
      meanSpeedPxPerSec: 0,
      lateralBowPx: 0,
      lateralBowPct: 0,
      bowPoint: start,
      bowChordPoint: start,
      fittsIdBits,
      tremorRatio: 0,
      powerLawCorr: 0,
      velocityCv: 0,
      landingErrorPx: distancePx,
      sampleCount: samples.length,
      coalescedFrameCount: samples.length,
      samplesPerFrame: 1,
      pollingRateHz,
      detectorChecks: emptyChecks,
      passCount: 0,
      botRiskVerdict: "Synthetic Flag",
    };
  }

  let pathLengthPx = 0;
  let peakSpeedPxPerSec = 0;
  let peakIdx = 0;
  let speedSum = 0;
  let maxAbsPerp = 0;
  let signedMaxPerp = 0;
  let bowPoint: Point2D = samples[0];
  let bowChordPoint: Point2D = start;

  const frameSet = new Set<number>();

  for (let i = 0; i < samples.length; i += 1) {
    const s = samples[i];
    frameSet.add(s.coalescedFrame);
    if (i > 0) {
      pathLengthPx += Math.hypot(
        s.x - samples[i - 1].x,
        s.y - samples[i - 1].y
      );
    }

    speedSum += s.speed;
    if (s.speed > peakSpeedPxPerSec) {
      peakSpeedPxPerSec = s.speed;
      peakIdx = i;
    }

    const relX = s.x - start.x;
    const relY = s.y - start.y;
    const along = relX * ux + relY * uy;
    const perp = relX * nx + relY * ny;
    if (Math.abs(perp) > maxAbsPerp) {
      maxAbsPerp = Math.abs(perp);
      signedMaxPerp = perp;
      bowPoint = { x: s.x, y: s.y };
      const clampedAlong = clamp(along, 0, distancePx);
      bowChordPoint = {
        x: start.x + ux * clampedAlong,
        y: start.y + uy * clampedAlong,
      };
    }
  }

  const durationMs = Math.max(1, samples[samples.length - 1].t - samples[0].t);
  const pathRatio = distancePx > 2 ? pathLengthPx / distancePx : 1;
  const meanSpeedPxPerSec = speedSum / samples.length;

  // Compute velocity variance & roughness (detects jagged WindMouse spikes vs smooth bell)
  let speedVar = 0;
  let absVelDelta = 0;
  let signFlips = 0;
  let prevDeltaSign = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const d = samples[i].speed - meanSpeedPxPerSec;
    speedVar += d * d;
    if (i > 0) {
      const dv = samples[i].speed - samples[i - 1].speed;
      absVelDelta += Math.abs(dv);
      if (Math.abs(dv) > peakSpeedPxPerSec * 0.025) {
        const sign = dv > 0 ? 1 : -1;
        if (prevDeltaSign !== 0 && sign !== prevDeltaSign) {
          signFlips += 1;
        }
        prevDeltaSign = sign;
      }
    }
  }
  const speedSd = Math.sqrt(speedVar / samples.length);
  const velocityCv =
    meanSpeedPxPerSec > 1e-6 ? speedSd / meanSpeedPxPerSec : 0;

  // Normalized peak time t_peak in [0, 1]
  const tPeak = clamp(
    (samples[peakIdx].t - samples[0].t) / durationMs,
    0,
    1
  );

  // Bell smoothness: total variation of unimodal bell is ~2 * peakSpeed;
  // erratic random walk oscillates well above 3.2 * peakSpeed
  const bellTotalVariationRatio =
    peakSpeedPxPerSec > 1 ? absVelDelta / peakSpeedPxPerSec : 0;

  const endWindowSpeed =
    samples
      .slice(Math.max(0, samples.length - 3))
      .reduce((acc, s) => acc + s.speed, 0) / Math.min(3, samples.length);

  // 2/3 power-law check: log(speed) vs log(curvature) across interior active movement
  const logCurvs: number[] = [];
  const logSpeeds: number[] = [];
  let maxCurv = 0;
  for (let i = 2; i < samples.length - 2; i += 1) {
    const u = (samples[i].t - samples[0].t) / durationMs;
    if (u < 0.08 || u > 0.96) continue;
    const c = samples[i].curvature;
    const v = samples[i].speed;
    if (c > maxCurv) maxCurv = c;
    if (c > 1e-5 && v > peakSpeedPxPerSec * 0.04) {
      logCurvs.push(Math.log(c));
      logSpeeds.push(Math.log(v));
    }
  }
  const powerLawCorr =
    logCurvs.length >= 6 ? pearsonCorrelation(logCurvs, logSpeeds) : 0;

  const tremorRatio = computeTremorBandRatio(samples, start, target);
  const coalescedFrameCount = Math.max(1, frameSet.size);
  const samplesPerFrame = samples.length / coalescedFrameCount;
  const lateralBowPct = distancePx > 2 ? (maxAbsPerp / distancePx) * 100 : 0;

  const last = samples[samples.length - 1];
  const landingErrorPx = Math.hypot(last.x - target.x, last.y - target.y);

  const detectorChecks: DetectorChecks = {
    asymmetricBell:
      tPeak >= 0.28 &&
      tPeak <= 0.50 &&
      peakSpeedPxPerSec / Math.max(1, meanSpeedPxPerSec) >= 1.38 &&
      endWindowSpeed <= peakSpeedPxPerSec * 0.4 &&
      bellTotalVariationRatio <= 3.4 &&
      signFlips <= 7,
    twoThirdsPowerLaw: maxCurv > 0.00025 && powerLawCorr <= -0.18,
    curvatureBand:
      lateralBowPct >= 1.8 &&
      lateralBowPct <= 16.5 &&
      pathRatio >= 1.006 &&
      pathRatio <= 1.24,
    coalescedSubSamples: samplesPerFrame >= 1.8,
    nonLinearVariance: velocityCv >= 0.30 && tremorRatio >= 0.14,
  };

  const passCount = Object.values(detectorChecks).filter(Boolean).length;
  let botRiskVerdict: BotRiskVerdict = "Synthetic Flag";
  if (passCount >= 4) {
    botRiskVerdict = "Human-Like";
  } else if (passCount >= 2) {
    botRiskVerdict = "Borderline";
  }

  return {
    distancePx,
    pathLengthPx,
    pathRatio,
    durationMs,
    tPeak,
    peakSpeedPxPerSec,
    meanSpeedPxPerSec,
    lateralBowPx: signedMaxPerp,
    lateralBowPct,
    bowPoint,
    bowChordPoint,
    fittsIdBits,
    tremorRatio,
    powerLawCorr,
    velocityCv,
    landingErrorPx,
    sampleCount: samples.length,
    coalescedFrameCount,
    samplesPerFrame,
    pollingRateHz,
    detectorChecks,
    passCount,
    botRiskVerdict,
  };
}

/**
 * Model 1: Linear Robot
 * Constant-velocity chord interpolation at uniform 60 Hz synthetic frame dispatch.
 */
export function simulateLinearReach(
  start: Point2D,
  target: Point2D,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  pollingRateHz: PollingRateHz = 500,
  seed = 1001
): SimulatedReach {
  const dist = Math.hypot(target.x - start.x, target.y - start.y);
  // Naive linear automation scales linearly with distance and ignores target width W
  const durationMs = clamp(120 + dist * 0.62, 160, 860);
  const stepMs = FRAME_MS_60HZ;
  const steps = Math.max(8, Math.round(durationMs / stepMs));

  const raw: RawPointSample[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const u = i / steps;
    raw.push({
      x: start.x + (target.x - start.x) * u,
      y: start.y + (target.y - start.y) * u,
      t: u * durationMs,
    });
  }

  const samples = populateKinematics(raw);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    pollingRateHz
  );

  return {
    id: `linear-${seed}`,
    model: "linear",
    seed,
    start,
    target,
    targetWidthPx,
    pollingRateHz,
    samples,
    metrics,
  };
}

/**
 * Model 2: WindMouse (Naive Gravity/Wind Random Walk)
 * Iterative vector steering with clipped maximum step speed and synthetic tick loop.
 */
export function simulateWindMouseReach(
  start: Point2D,
  target: Point2D,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  pollingRateHz: PollingRateHz = 500,
  seed = 1001
): SimulatedReach {
  const rng = createRng(seed ^ 0x6a09e667);
  const dist0 = Math.hypot(target.x - start.x, target.y - start.y);

  const gravity = 8.6;
  const windInit = 3.6;
  const maxStepBase = clamp(dist0 / 26, 7.5, 16.5);
  const targetArea = Math.max(12, dist0 * 0.08);

  let cx = start.x;
  let cy = start.y;
  let wx = 0;
  let wy = 0;
  let vx = 0;
  let vy = 0;
  let wind = windInit;
  let maxStep = maxStepBase;
  let t = 0;

  const raw: RawPointSample[] = [{ x: cx, y: cy, t: 0 }];
  const sqrt3 = Math.sqrt(3);
  const sqrt5 = Math.sqrt(5);

  const maxIters = 180;
  for (let iter = 0; iter < maxIters; iter += 1) {
    const dx = target.x - cx;
    const dy = target.y - cy;
    const d = Math.hypot(dx, dy);
    if (d < 1.5) break;

    const windMag = Math.min(wind, d);
    if (d >= targetArea) {
      wx = wx / sqrt3 + (rng.range(-1, 1) * windMag) / sqrt5;
      wy = wy / sqrt3 + (rng.range(-1, 1) * windMag) / sqrt5;
    } else {
      wx /= sqrt3;
      wy /= sqrt3;
      if (maxStep < 3) {
        maxStep = rng.range(3, 6);
      } else {
        maxStep /= Math.SQRT2;
      }
      wind = Math.max(0.5, wind / sqrt3);
    }

    vx += wx + (gravity * dx) / d;
    vy += wy + (gravity * dy) / d;

    const vMag = Math.hypot(vx, vy);
    if (vMag > maxStep) {
      const clipped = maxStep / 2 + rng.next() * (maxStep / 2);
      vx = (vx / vMag) * clipped;
      vy = (vy / vMag) * clipped;
    }

    cx += vx;
    cy += vy;

    // Naive timer-driven loop ticks (~11-18 ms, ~68 Hz average -> no high-Hz coalescing)
    const dt = rng.range(11.5, 18.5);
    t += dt;
    raw.push({ x: cx, y: cy, t });
  }

  raw.push({
    x: target.x,
    y: target.y,
    t: t + rng.range(10, 16),
  });

  const samples = populateKinematics(raw);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    pollingRateHz
  );

  return {
    id: `windmouse-${seed}`,
    model: "windmouse",
    seed,
    start,
    target,
    targetWidthPx,
    pollingRateHz,
    samples,
    metrics,
  };
}

/**
 * Model 3: Sigma-Lognormal (Human v4)
 * Plamondon asymmetric lognormal velocity profile + Meyer corrective submovement
 * + smooth lateral bow + 2/3 curvature power-law braking + 8-12 Hz physiological
 * micro-tremor + 125 / 500 / 1,000 Hz HID polling quantization & 60 Hz coalescing.
 */
export function simulateSigmaLognormalReach(
  start: Point2D,
  target: Point2D,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  pollingRateHz: PollingRateHz = 500,
  seed = 1001
): SimulatedReach {
  const rng = createRng(seed ^ 0xbb67ae85);
  const dx = target.x - start.x;
  const dy = target.y - start.y;
  const dist = Math.hypot(dx, dy);
  const safeDist = Math.max(1, dist);
  const ux = dx / safeDist;
  const uy = dy / safeDist;
  const nx = -uy;
  const ny = ux;

  // Fitts's Law movement time: MT = a + b * log2(D / W + 1) + motor noise
  const fittsId = Math.log2(dist / Math.max(4, targetWidthPx) + 1);
  const durationMs = clamp(
    86 + 114 * fittsId + rng.gaussian() * 14,
    210,
    980
  );

  // Primary Plamondon lognormal impulse: mode pinned cleanly in human [0.33, 0.42] band
  const sigma1 = rng.range(0.24, 0.30);
  const peakMode = rng.range(0.34, 0.42);
  const mu1 = Math.log(peakMode) + sigma1 * sigma1;

  // Secondary Meyer corrective submovement in deceleration tail (~0.75-0.86)
  const t02 = rng.range(0.56, 0.63);
  const sigma2 = rng.range(0.20, 0.26);
  const mu2 = Math.log(0.18) + sigma2 * sigma2;
  const w2 = rng.range(0.065, 0.115);

  // Smooth lateral wrist/elbow bow geometry
  const angleBias = Math.sin(Math.atan2(dy, dx) * 2) >= 0 ? 0.56 : 0.44;
  const bowSign = rng.next() < angleBias ? 1 : -1;
  const bowRatio = rng.range(0.048, 0.104);
  const bowSkew = rng.range(0.86, 1.04);

  // Terminal corrective hook & realistic aperture landing micro-error
  const hasOvershoot = rng.next() < 0.58;
  const overshootPx = hasOvershoot ? rng.range(1.6, 3.8) : -rng.range(0.8, 2.2);
  const hookLatPx = -bowSign * clamp(dist * rng.range(0.014, 0.024), 2.8, 7.2);
  const settleRadius = Math.min(targetWidthPx * 0.16, rng.range(0.5, 2.4));
  const settleAngle = rng.range(0, Math.PI * 2);
  const endOffsetX = Math.cos(settleAngle) * settleRadius;
  const endOffsetY = Math.sin(settleAngle) * settleRadius;

  // Parametric geometry P(s) for s in [0, 1]
  const evalGeometry = (s: number): Point2D => {
    const clampedS = clamp(s, 0, 1);
    // Primary smooth wrist arc
    const baseBow =
      bowSign *
      bowRatio *
      dist *
      Math.pow(Math.sin(Math.PI * Math.pow(clampedS, bowSkew)), 1.08);

    // Localized terminal corrective hook near landing (creates authentic curvature increase at low speed)
    const hookEnv =
      Math.exp(-Math.pow((clampedS - 0.87) / 0.075, 2)) *
      smoothstep(0.65, 0.80, clampedS) *
      (1 - smoothstep(0.95, 1.0, clampedS));
    const latOffset = baseBow + hookLatPx * hookEnv;

    const alongOvershoot =
      overshootPx *
      Math.exp(-Math.pow((clampedS - 0.90) / 0.055, 2)) *
      smoothstep(0.72, 0.84, clampedS) *
      (1 - smoothstep(0.96, 1.0, clampedS));

    const settleBlend = smoothstep(0.75, 1.0, clampedS);
    const along = clampedS * dist + alongOvershoot;

    return {
      x: start.x + ux * along + nx * latOffset + endOffsetX * settleBlend,
      y: start.y + uy * along + ny * latOffset + endOffsetY * settleBlend,
    };
  };

  // Precompute dense geometric curvature profile kappa(s) on N=320 grid
  const GRID = 320;
  const geomPts: Point2D[] = new Array(GRID + 1);
  const geomCurv = new Float64Array(GRID + 1);
  for (let i = 0; i <= GRID; i += 1) {
    geomPts[i] = evalGeometry(i / GRID);
  }
  for (let i = 1; i < GRID; i += 1) {
    const p0 = geomPts[Math.max(0, i - 3)];
    const p1 = geomPts[i];
    const p2 = geomPts[Math.min(GRID, i + 3)];
    const a = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const b = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const c = Math.hypot(p2.x - p0.x, p2.y - p0.y);
    const area2 = Math.abs(
      (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)
    );
    geomCurv[i] = a * b * c > 1e-8 ? (2 * area2) / (a * b * c) : 0;
  }
  geomCurv[0] = geomCurv[1];
  geomCurv[GRID] = geomCurv[GRID - 1];

  // Step 1: Integrate raw Sigma-Lognormal speed profile to get baseline s0(u)
  const vRaw = new Float64Array(GRID + 1);
  const s0 = new Float64Array(GRID + 1);
  let totalRaw = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const u = i / GRID;
    const taper = 1 - smoothstep(0.89, 1.0, u);
    const v1 = lognormalPdf(u, mu1, sigma1) * taper;
    const v2 =
      u > t02
        ? w2 * lognormalPdf(u - t02, mu2, sigma2) * (1 - smoothstep(0.93, 1.0, u))
        : 0;
    vRaw[i] = Math.max(0, v1 + v2);
    if (i > 0) {
      totalRaw += 0.5 * (vRaw[i - 1] + vRaw[i]) / GRID;
      s0[i] = totalRaw;
    }
  }
  const invRaw = totalRaw > 1e-9 ? 1 / totalRaw : 1;
  for (let i = 0; i <= GRID; i += 1) s0[i] *= invRaw;

  // Step 2: Apply 2/3 curvature power-law modulation v ~ kappa^(-1/3)
  const kappaRef = 1.4 / Math.max(dist, 45);
  const sMod = new Float64Array(GRID + 1);
  let totalMod = 0;
  let prevVMod = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const sIdx = Math.min(GRID, Math.round(s0[i] * GRID));
    const powerLawBrake = Math.pow(
      kappaRef / (kappaRef + geomCurv[sIdx] * 1.45),
      1 / 3
    );
    const vMod = vRaw[i] * powerLawBrake;
    if (i > 0) {
      totalMod += 0.5 * (prevVMod + vMod) / GRID;
      sMod[i] = totalMod;
    }
    prevVMod = vMod;
  }
  const invMod = totalMod > 1e-9 ? 1 / totalMod : 1;
  for (let i = 0; i <= GRID; i += 1) sMod[i] *= invMod;

  // Lookup interpolated s(u) for arbitrary normalized time u in [0, 1]
  const evalProgress = (u: number): number => {
    const clampedU = clamp(u, 0, 1);
    const f = clampedU * GRID;
    const lo = Math.floor(f);
    const hi = Math.min(GRID, lo + 1);
    const frac = f - lo;
    return sMod[lo] * (1 - frac) + sMod[hi] * frac;
  };

  // Physiological 8-12 Hz micro-tremor (3 incommensurate narrowband components)
  const f1 = rng.range(8.4, 9.3);
  const f2 = rng.range(9.7, 10.6);
  const f3 = rng.range(11.0, 11.8);
  const p1 = rng.range(0, Math.PI * 2);
  const p2 = rng.range(0, Math.PI * 2);
  const p3 = rng.range(0, Math.PI * 2);
  const tremorAmp = clamp(dist * 0.0011, 0.24, 0.52);

  // Sample at exact hardware USB HID polling rate (125 / 500 / 1,000 Hz)
  const dtNominal = 1000 / pollingRateHz;
  const raw: RawPointSample[] = [];
  let tCursor = 0;
  while (tCursor < durationMs) {
    const u = clamp(tCursor / durationMs, 0, 1);
    const s = evalProgress(u);
    const pt = evalGeometry(s);

    const tSec = tCursor / 1000;
    const tremorEnv =
      smoothstep(0.0, 0.06, u) * (0.38 + 0.62 * Math.sin(Math.PI * u));
    const tremorSignal =
      (0.45 * Math.sin(2 * Math.PI * f1 * tSec + p1) +
        0.35 * Math.sin(2 * Math.PI * f2 * tSec + p2) +
        0.2 * Math.sin(2 * Math.PI * f3 * tSec + p3)) *
      tremorAmp *
      tremorEnv;

    raw.push({
      x: pt.x + nx * tremorSignal,
      y: pt.y + ny * tremorSignal,
      t: tCursor,
    });

    const jitter = clamp(rng.gaussian() * dtNominal * 0.04, -dtNominal * 0.12, dtNominal * 0.12);
    tCursor += Math.max(dtNominal * 0.65, dtNominal + jitter);
  }

  // Final settle point at exact movement duration
  const finalPt = evalGeometry(1);
  raw.push({
    x: finalPt.x,
    y: finalPt.y,
    t: durationMs,
  });

  const samples = populateKinematics(raw);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    pollingRateHz
  );

  return {
    id: `sigma-${seed}`,
    model: "sigma-lognormal",
    seed,
    start,
    target,
    targetWidthPx,
    pollingRateHz,
    samples,
    metrics,
  };
}

export function simulateReach(
  model: ModelId,
  start: Point2D,
  target: Point2D,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  pollingRateHz: PollingRateHz = 500,
  seed = 1001
): SimulatedReach {
  switch (model) {
    case "sigma-lognormal":
      return simulateSigmaLognormalReach(
        start,
        target,
        targetWidthPx,
        pollingRateHz,
        seed
      );
    case "windmouse":
      return simulateWindMouseReach(
        start,
        target,
        targetWidthPx,
        pollingRateHz,
        seed
      );
    case "linear":
      return simulateLinearReach(
        start,
        target,
        targetWidthPx,
        pollingRateHz,
        seed
      );
  }
}

export function simulateAllModels(
  start: Point2D,
  target: Point2D,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  pollingRateHz: PollingRateHz = 500,
  seed = 1001
): ReachBundle {
  return {
    "sigma-lognormal": simulateSigmaLognormalReach(
      start,
      target,
      targetWidthPx,
      pollingRateHz,
      seed
    ),
    windmouse: simulateWindMouseReach(
      start,
      target,
      targetWidthPx,
      pollingRateHz,
      seed
    ),
    linear: simulateLinearReach(
      start,
      target,
      targetWidthPx,
      pollingRateHz,
      seed
    ),
  };
}

/**
 * Generates ISO 9241-9 8-target Fitts's Law circular ring centered in the stage
 * and returns both target coordinates and the canonical opposite-side traversal order.
 */
export function createFittsRingTargets(
  centerX = STAGE_WIDTH / 2,
  centerY = STAGE_HEIGHT / 2,
  radius = 178
): { targets: Point2D[]; sequence: number[] } {
  const count = 8;
  const targets: Point2D[] = [];
  for (let i = 0; i < count; i += 1) {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / count;
    targets.push({
      x: Math.round(centerX + Math.cos(angle) * radius),
      y: Math.round(centerY + Math.sin(angle) * radius),
    });
  }
  // Canonical ISO 9241-9 alternating across-ring traversal
  const sequence = [0, 4, 1, 5, 2, 6, 3, 7, 0];
  return { targets, sequence };
}

/**
 * Calibrated scientific velocity heatmap ramp:
 * deep slate/indigo (slow start & settle) -> indigo -> sky-400 -> cyan-300 -> amber-400 peak.
 * Used exclusively for speed-encoded trajectory segments and speed scale legends.
 */
const VELOCITY_HEAT_STOPS: ReadonlyArray<{
  stop: number;
  rgb: readonly [number, number, number];
}> = [
  { stop: 0.0, rgb: [71, 85, 105] }, // slate-600 (#475569)
  { stop: 0.3, rgb: [99, 102, 241] }, // indigo-500 (#6366f1)
  { stop: 0.62, rgb: [56, 189, 248] }, // sky-400 (#38bdf8)
  { stop: 0.84, rgb: [103, 232, 249] }, // cyan-300 (#67e8f9)
  { stop: 1.0, rgb: [251, 191, 36] }, // amber-400 (#fbbf24)
];

export const VELOCITY_HEAT_GRADIENT_CSS =
  "linear-gradient(90deg, #475569 0%, #6366f1 30%, #38bdf8 62%, #67e8f9 84%, #fbbf24 100%)";

function rgbToHex(r: number, g: number, b: number): string {
  const toByte = (v: number): string =>
    clamp(Math.round(v), 0, 255).toString(16).padStart(2, "0");
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

export function velocityToHeatColor(normalizedSpeed: number): string {
  const u = clamp(Number.isFinite(normalizedSpeed) ? normalizedSpeed : 0, 0, 1);
  for (let i = 0; i < VELOCITY_HEAT_STOPS.length - 1; i += 1) {
    const a = VELOCITY_HEAT_STOPS[i];
    const b = VELOCITY_HEAT_STOPS[i + 1];
    if (u >= a.stop && u <= b.stop) {
      const local = (u - a.stop) / Math.max(1e-6, b.stop - a.stop);
      return rgbToHex(
        a.rgb[0] + (b.rgb[0] - a.rgb[0]) * local,
        a.rgb[1] + (b.rgb[1] - a.rgb[1]) * local,
        a.rgb[2] + (b.rgb[2] - a.rgb[2]) * local
      );
    }
  }
  const last = VELOCITY_HEAT_STOPS[VELOCITY_HEAT_STOPS.length - 1].rgb;
  return rgbToHex(last[0], last[1], last[2]);
}

function interpolateSampleAt(
  samples: TrajectorySample[],
  tMs: number
): TrajectorySample {
  if (samples.length === 1 || tMs <= samples[0].t) return samples[0];
  const last = samples[samples.length - 1];
  if (tMs >= last.t) return last;

  let lo = 0;
  let hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= tMs) lo = mid;
    else hi = mid;
  }
  const a = samples[lo];
  const b = samples[hi];
  const frac = (tMs - a.t) / Math.max(1e-6, b.t - a.t);
  return {
    ...a,
    x: a.x + (b.x - a.x) * frac,
    y: a.y + (b.y - a.y) * frac,
    t: tMs,
    speed: a.speed + (b.speed - a.speed) * frac,
  };
}

/**
 * Builds velocity-colored SVG trajectory segments up to `tMs`,
 * normalizing instantaneous speed `v(t)` against `peakSpeedPxPerSec`.
 */
export function buildSpeedHeatSegments(
  samples: TrajectorySample[],
  tMs: number,
  peakSpeedPxPerSec: number,
  maxSegments = 160
): SpeedHeatSegment[] {
  if (samples.length < 2) return [];

  const visible: TrajectorySample[] = [];
  for (let i = 0; i < samples.length; i += 1) {
    if (samples[i].t <= tMs) {
      visible.push(samples[i]);
    } else {
      break;
    }
  }
  if (visible.length === 0) return [];

  const head = interpolateSampleAt(samples, tMs);
  const lastVis = visible[visible.length - 1];
  if (Math.hypot(head.x - lastVis.x, head.y - lastVis.y) > 0.05) {
    visible.push(head);
  }
  if (visible.length < 2) return [];

  const sampled: TrajectorySample[] = [];
  const stride = Math.max(1, Math.floor((visible.length - 1) / maxSegments));
  for (let i = 0; i < visible.length - 1; i += stride) {
    sampled.push(visible[i]);
  }
  sampled.push(visible[visible.length - 1]);

  const peak = Math.max(1e-3, peakSpeedPxPerSec);
  const segments: SpeedHeatSegment[] = [];
  for (let i = 0; i < sampled.length - 1; i += 1) {
    const a = sampled[i];
    const b = sampled[i + 1];
    const speed = 0.5 * (a.speed + b.speed);
    const normalizedSpeed = clamp(speed / peak, 0, 1);
    segments.push({
      x1: a.x,
      y1: a.y,
      x2: b.x,
      y2: b.y,
      speed,
      normalizedSpeed,
      color: velocityToHeatColor(normalizedSpeed),
    });
  }
  return segments;
}

/**
 * Computes a calibrated 0-100 biomechanical Human-Likeness Score aligned with
 * the 5 neuromotor checks (20 points per physiological axis).
 */
export function computeHumanLikenessScore(metrics: TrajectoryMetrics): number {
  const c = metrics.detectorChecks;

  // 1. Asymmetric Plamondon Bell (0-20)
  const distFromBand =
    metrics.tPeak < 0.28
      ? 0.28 - metrics.tPeak
      : metrics.tPeak > 0.5
        ? metrics.tPeak - 0.5
        : 0;
  const peakTimePts =
    distFromBand === 0
      ? 10 - Math.abs(metrics.tPeak - 0.38) * 10
      : Math.max(0, 8 - distFromBand * 44);
  const pmr = metrics.peakSpeedPxPerSec / Math.max(1, metrics.meanSpeedPxPerSec);
  const shapePts = clamp((pmr - 1.05) / 0.45, 0, 1) * 10;
  let bellAxis = clamp(peakTimePts + shapePts, 0, 20);
  bellAxis = c.asymmetricBell ? Math.max(17, bellAxis) : Math.min(11, bellAxis);

  // 2. 2/3 Curvature Power Law (0-20)
  let powerAxis = 0;
  if (c.twoThirdsPowerLaw) {
    powerAxis = 16 + clamp((-metrics.powerLawCorr - 0.18) / 0.36, 0, 1) * 4;
  } else if (metrics.powerLawCorr < 0 && metrics.lateralBowPct >= 0.4) {
    powerAxis = clamp(-metrics.powerLawCorr / 0.18, 0, 1) * 10;
  }

  // 3. Curvature & Path Ratio Band (0-20)
  let bowPts = 0;
  if (metrics.lateralBowPct >= 1.8 && metrics.lateralBowPct <= 16.5) {
    bowPts = clamp(10 - Math.abs(metrics.lateralBowPct - 7.5) * 0.22, 7.5, 10);
  } else if (metrics.lateralBowPct > 0.2 && metrics.lateralBowPct < 1.8) {
    bowPts = (metrics.lateralBowPct / 1.8) * 6;
  } else if (metrics.lateralBowPct > 16.5) {
    bowPts = Math.max(0, 7 - (metrics.lateralBowPct - 16.5) * 0.6);
  }

  let ratioPts = 0;
  if (metrics.pathRatio >= 1.006 && metrics.pathRatio <= 1.24) {
    ratioPts = clamp(10 - Math.abs(metrics.pathRatio - 1.055) * 14, 7.5, 10);
  } else if (metrics.pathRatio > 1.001 && metrics.pathRatio < 1.006) {
    ratioPts = ((metrics.pathRatio - 1.001) / 0.005) * 6;
  } else if (metrics.pathRatio > 1.24) {
    ratioPts = Math.max(0, 6 - (metrics.pathRatio - 1.24) * 18);
  }
  let curvAxis = clamp(bowPts + ratioPts, 0, 20);
  curvAxis = c.curvatureBand ? Math.max(16, curvAxis) : Math.min(10, curvAxis);

  // 4. Coalesced HID Sub-Samples (0-20)
  const coalescedAxis = c.coalescedSubSamples
    ? 15 + clamp((metrics.samplesPerFrame - 1.8) / 3.5, 0, 1) * 5
    : clamp((metrics.samplesPerFrame - 1.0) / 0.8, 0, 1) * 10;

  // 5. Non-Linear Velocity Variance & 8-12 Hz Tremor (0-20)
  const cvPts = clamp(metrics.velocityCv / 0.42, 0, 1) * 10;
  const tremorPts = clamp(metrics.tremorRatio / 0.22, 0, 1) * 10;
  let varianceAxis = clamp(cvPts + tremorPts, 0, 20);
  varianceAxis = c.nonLinearVariance
    ? Math.max(16, varianceAxis)
    : Math.min(11, varianceAxis);

  return Math.round(
    clamp(bellAxis + powerAxis + curvAxis + coalescedAxis + varianceAxis, 0, 100)
  );
}

function snapPollingRate(estimatedHz: number): PollingRateHz {
  if (estimatedHz >= 720) return 1000;
  if (estimatedHz >= 280) return 500;
  if (estimatedHz >= 92) return 125;
  return 60;
}

/**
 * Evaluates raw captured pointermove / getCoalescedEvents coordinates through
 * the exact same biomechanical kinematics & detector pipeline as synthetic models.
 */
export function analyzeCapturedReach(
  rawSamples: RawPointerSample[],
  start: Point2D,
  target: Point2D,
  targetWidthPx = 36,
  options: {
    id?: string;
    label?: string;
    source?: "live-mouse" | "sample-hand";
  } = {}
): CapturedReachEvaluation {
  const valid = rawSamples.filter(
    (p) =>
      Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.t)
  );

  if (valid.length < 2) {
    const fallbackSamples = populateKinematics([
      { x: start.x, y: start.y, t: 0 },
      { x: target.x, y: target.y, t: 16 },
    ]);
    const metrics = computeTrajectoryMetrics(
      fallbackSamples,
      start,
      target,
      targetWidthPx,
      60
    );
    return {
      id: options.id ?? "captured-empty",
      label: options.label ?? "Your Hand",
      source: options.source ?? "live-mouse",
      start,
      target,
      targetWidthPx,
      estimatedHz: 60,
      samples: fallbackSamples,
      metrics,
      humanLikenessScore: computeHumanLikenessScore(metrics),
    };
  }

  const t0 = valid[0].t;
  const normalized: RawPointSample[] = [];
  const positiveDts: number[] = [];

  for (let i = 0; i < valid.length; i += 1) {
    const rawT = Math.max(0, valid[i].t - t0);
    const prevT = normalized.length > 0 ? normalized[normalized.length - 1].t : -1;
    // Preserve coalesced ordering even when OS timer quantizes equal timestamps
    const t = i === 0 ? 0 : rawT <= prevT ? prevT + 0.35 : rawT;
    if (i > 0 && rawT > prevT) {
      positiveDts.push(rawT - prevT);
    }
    normalized.push({ x: valid[i].x, y: valid[i].y, t });
  }

  let estimatedHz = 60;
  if (positiveDts.length >= 2) {
    const sorted = [...positiveDts].sort((a, b) => a - b);
    const medianDt = sorted[Math.floor(sorted.length / 2)];
    estimatedHz = Math.round(clamp(1000 / Math.max(0.5, medianDt), 30, 1200));
  } else {
    const spanMs = Math.max(1, normalized[normalized.length - 1].t);
    estimatedHz = Math.round(
      clamp(((normalized.length - 1) * 1000) / spanMs, 30, 1200)
    );
  }

  const snappedHz = snapPollingRate(estimatedHz);
  const samples = populateKinematics(normalized);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    snappedHz
  );

  return {
    id: options.id ?? `captured-${Math.round(t0)}`,
    label: options.label ?? "Your Hand",
    source: options.source ?? "live-mouse",
    start,
    target,
    targetWidthPx,
    estimatedHz,
    samples,
    metrics,
    humanLikenessScore: computeHumanLikenessScore(metrics),
  };
}

/**
 * Generates a deterministic, realistic recorded-style human hand reach
 * (500 Hz optical mouse with organic launch hesitation, distinct natural wrist bow,
 * 8-12 Hz finger micro-tremor, and Meyer deceleration sub-impulse) so visitors on
 * touchscreens or automated suites can run a full 4-way comparison immediately.
 */
export function generateSampleHumanCapture(
  start: Point2D,
  target: Point2D,
  targetWidthPx = 36,
  variantIndex = 0
): CapturedReachEvaluation {
  const rng = createRng(98173 + variantIndex * 7919);
  const dx = target.x - start.x;
  const dy = target.y - start.y;
  const dist = Math.hypot(dx, dy);
  const safeDist = Math.max(1, dist);
  const ux = dx / safeDist;
  const uy = dy / safeDist;
  const nx = -uy;
  const ny = ux;

  const fittsId = Math.log2(dist / Math.max(4, targetWidthPx) + 1);
  const durationMs = clamp(104 + 118 * fittsId + rng.gaussian() * 12, 260, 880);

  // Slightly distinct human kinematic parameters vs default v4 simulation
  const sigma1 = rng.range(0.26, 0.31);
  const peakMode = rng.range(0.35, 0.43);
  const mu1 = Math.log(peakMode) + sigma1 * sigma1;

  const t02 = rng.range(0.58, 0.65);
  const sigma2 = rng.range(0.19, 0.24);
  const mu2 = Math.log(0.16) + sigma2 * sigma2;
  const w2 = rng.range(0.08, 0.13);

  const bowSign = variantIndex % 2 === 0 ? -1 : 1;
  const bowRatio = rng.range(0.056, 0.088);
  const bowSkew = rng.range(0.92, 1.08);
  const hookLatPx = -bowSign * clamp(dist * rng.range(0.015, 0.022), 3.2, 7.6);
  const overshootPx = rng.range(2.0, 4.4);
  const settleRadius = Math.min(targetWidthPx * 0.18, rng.range(1.2, 3.8));
  const settleAngle = rng.range(0, Math.PI * 2);
  const endOffsetX = Math.cos(settleAngle) * settleRadius;
  const endOffsetY = Math.sin(settleAngle) * settleRadius;

  const evalGeom = (s: number): Point2D => {
    const cs = clamp(s, 0, 1);
    const primaryArc =
      bowSign *
      bowRatio *
      dist *
      Math.pow(Math.sin(Math.PI * Math.pow(cs, bowSkew)), 1.12);
    const organicWave =
      Math.sin(2 * Math.PI * cs) * dist * 0.0045 * smoothstep(0.05, 0.25, cs) * (1 - smoothstep(0.8, 1, cs));
    const hookEnv =
      Math.exp(-Math.pow((cs - 0.88) / 0.072, 2)) *
      smoothstep(0.66, 0.8, cs) *
      (1 - smoothstep(0.96, 1.0, cs));
    const lat = primaryArc + organicWave + hookLatPx * hookEnv;

    const alongOver =
      overshootPx *
      Math.exp(-Math.pow((cs - 0.91) / 0.052, 2)) *
      smoothstep(0.72, 0.85, cs) *
      (1 - smoothstep(0.97, 1.0, cs));
    const settle = smoothstep(0.76, 1.0, cs);
    const along = cs * dist + alongOver;

    return {
      x: start.x + ux * along + nx * lat + endOffsetX * settle,
      y: start.y + uy * along + ny * lat + endOffsetY * settle,
    };
  };

  const GRID = 300;
  const geomPts: Point2D[] = new Array(GRID + 1);
  const geomCurv = new Float64Array(GRID + 1);
  for (let i = 0; i <= GRID; i += 1) geomPts[i] = evalGeom(i / GRID);
  for (let i = 1; i < GRID; i += 1) {
    const p0 = geomPts[Math.max(0, i - 3)];
    const p1 = geomPts[i];
    const p2 = geomPts[Math.min(GRID, i + 3)];
    const a = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const b = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const c = Math.hypot(p2.x - p0.x, p2.y - p0.y);
    const area2 = Math.abs(
      (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)
    );
    geomCurv[i] = a * b * c > 1e-8 ? (2 * area2) / (a * b * c) : 0;
  }
  geomCurv[0] = geomCurv[1];
  geomCurv[GRID] = geomCurv[GRID - 1];

  const vRaw = new Float64Array(GRID + 1);
  const s0 = new Float64Array(GRID + 1);
  let totalRaw = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const u = i / GRID;
    const taper = 1 - smoothstep(0.88, 1.0, u);
    const v1 = lognormalPdf(u, mu1, sigma1) * taper;
    const v2 =
      u > t02
        ? w2 * lognormalPdf(u - t02, mu2, sigma2) * (1 - smoothstep(0.92, 1.0, u))
        : 0;
    vRaw[i] = Math.max(0, v1 + v2);
    if (i > 0) {
      totalRaw += (0.5 * (vRaw[i - 1] + vRaw[i])) / GRID;
      s0[i] = totalRaw;
    }
  }
  const invRaw = totalRaw > 1e-9 ? 1 / totalRaw : 1;
  for (let i = 0; i <= GRID; i += 1) s0[i] *= invRaw;

  const kappaRef = 1.4 / Math.max(dist, 45);
  const sMod = new Float64Array(GRID + 1);
  let totalMod = 0;
  let prevVMod = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const sIdx = Math.min(GRID, Math.round(s0[i] * GRID));
    const brake = Math.pow(
      kappaRef / (kappaRef + geomCurv[sIdx] * 1.55),
      1 / 3
    );
    const vMod = vRaw[i] * brake;
    if (i > 0) {
      totalMod += (0.5 * (prevVMod + vMod)) / GRID;
      sMod[i] = totalMod;
    }
    prevVMod = vMod;
  }
  const invMod = totalMod > 1e-9 ? 1 / totalMod : 1;
  for (let i = 0; i <= GRID; i += 1) sMod[i] *= invMod;

  const evalProgress = (u: number): number => {
    const f = clamp(u, 0, 1) * GRID;
    const lo = Math.floor(f);
    const hi = Math.min(GRID, lo + 1);
    const frac = f - lo;
    return sMod[lo] * (1 - frac) + sMod[hi] * frac;
  };

  const f1 = rng.range(8.6, 9.5);
  const f2 = rng.range(9.9, 10.8);
  const f3 = rng.range(11.1, 11.9);
  const p1 = rng.range(0, Math.PI * 2);
  const p2 = rng.range(0, Math.PI * 2);
  const p3 = rng.range(0, Math.PI * 2);
  const tremorAmp = clamp(dist * 0.0012, 0.3, 0.56);

  const raw: RawPointerSample[] = [];
  const dtNominal = 2.0; // 500 Hz optical mouse HID polling
  let tCursor = 0;
  while (tCursor < durationMs) {
    const u = clamp(tCursor / durationMs, 0, 1);
    const pt = evalGeom(evalProgress(u));
    const tSec = tCursor / 1000;
    const env = smoothstep(0.0, 0.07, u) * (0.4 + 0.6 * Math.sin(Math.PI * u));
    const tremor =
      (0.46 * Math.sin(2 * Math.PI * f1 * tSec + p1) +
        0.34 * Math.sin(2 * Math.PI * f2 * tSec + p2) +
        0.2 * Math.sin(2 * Math.PI * f3 * tSec + p3)) *
      tremorAmp *
      env;
    // Subtle optical sensor quantization (~0.15 px)
    const sensorNoise = rng.gaussian() * 0.09;
    raw.push({
      x: pt.x + nx * (tremor + sensorNoise),
      y: pt.y + ny * (tremor + sensorNoise),
      t: tCursor,
    });
    const jitter = clamp(rng.gaussian() * 0.14, -0.35, 0.35);
    tCursor += Math.max(1.2, dtNominal + jitter);
  }
  const finalPt = evalGeom(1);
  raw.push({ x: finalPt.x, y: finalPt.y, t: durationMs });

  return analyzeCapturedReach(raw, start, target, targetWidthPx, {
    id: `sample-human-${variantIndex}`,
    label: "Sample Human Hand (500 Hz)",
    source: "sample-hand",
  });
}

export function deriveLognormalMu(
  peakTimingBias: number,
  sigma: number
): number {
  const safeMode = clamp(peakTimingBias, 0.12, 0.85);
  return Math.log(safeMode) + sigma * sigma;
}

export const ENGINE_PRESETS: EnginePreset[] = [
  {
    id: "naive-linear",
    label: "Naive Linear",
    description:
      "Flat chord interpolation at 60 Hz with zero bow, zero curvature braking, and zero micro-tremor.",
    params: {
      sigma: 0.62,
      peakTimingBias: 0.64,
      lateralBowPct: 0.0,
      powerLawExponent: 0.0,
      correctiveRate: 0.0,
      tremorAmpPx: 0.0,
      pollingRateHz: 60,
    },
  },
  {
    id: "spring-windmouse",
    label: "Spring WindMouse",
    description:
      "Late-peaking spring-damped walk at 60 Hz lacking curvature braking and physiological tremor.",
    params: {
      sigma: 0.48,
      peakTimingBias: 0.6,
      lateralBowPct: 2.2,
      powerLawExponent: 0.02,
      correctiveRate: 0.08,
      tremorAmpPx: 0.04,
      pollingRateHz: 60,
    },
  },
  {
    id: "balanced-v4",
    label: "Balanced Human v4",
    description:
      "Canonical Plamondon Sigma-Lognormal impulse with 2/3 power-law braking, Meyer settle, and 500 Hz HID coalescing.",
    params: {
      sigma: 0.27,
      peakTimingBias: 0.38,
      lateralBowPct: 7.4,
      powerLawExponent: 0.33,
      correctiveRate: 0.65,
      tremorAmpPx: 0.42,
      pollingRateHz: 500,
    },
  },
  {
    id: "precision-artist",
    label: "High-Precision Artist",
    description:
      "Tight controlled wrist arc, crisp early peak, deliberate corrective landing, and 1,000 Hz sensor polling.",
    params: {
      sigma: 0.23,
      peakTimingBias: 0.34,
      lateralBowPct: 5.6,
      powerLawExponent: 0.37,
      correctiveRate: 0.85,
      tremorAmpPx: 0.34,
      pollingRateHz: 1000,
    },
  },
  {
    id: "fatigued-late-night",
    label: "Fatigued Late-Night",
    description:
      "Wider relaxed elbow bow, heavier deceleration tail, stronger 8-12 Hz physiological tremor, and 125 Hz office polling.",
    params: {
      sigma: 0.34,
      peakTimingBias: 0.44,
      lateralBowPct: 12.2,
      powerLawExponent: 0.29,
      correctiveRate: 0.9,
      tremorAmpPx: 0.84,
      pollingRateHz: 125,
    },
  },
];

/**
 * Pure parametric kinematics simulator for the interactive Engine Sandbox.
 * Maps explicit user-controlled biomechanics sliders directly into trajectory physics
 * with zero unsafe evaluation.
 */
export function simulateCustomKinematics(
  start: Point2D,
  target: Point2D,
  params: CustomEngineParams,
  targetWidthPx = DEFAULT_TARGET_WIDTH,
  seed = 4242
): SimulatedReach {
  const rng = createRng(seed ^ 0x3c6ef372);
  const dx = target.x - start.x;
  const dy = target.y - start.y;
  const dist = Math.hypot(dx, dy);
  const safeDist = Math.max(1, dist);
  const ux = dx / safeDist;
  const uy = dy / safeDist;
  const nx = -uy;
  const ny = ux;

  const sigma1 = clamp(params.sigma, 0.12, 0.65);
  const peakTarget = clamp(params.peakTimingBias, 0.18, 0.78);
  const bowPct = clamp(params.lateralBowPct, 0, 22);
  const beta = clamp(params.powerLawExponent, 0, 0.65);
  const corrective = clamp(params.correctiveRate, 0, 1);
  const tremorAmp = clamp(params.tremorAmpPx, 0, 1.8);
  const pollingRateHz = params.pollingRateHz;

  const fittsId = Math.log2(dist / Math.max(4, targetWidthPx) + 1);
  const durationMs = clamp(
    88 + 114 * fittsId + (sigma1 - 0.27) * 90 + corrective * 22 + rng.gaussian() * 8,
    200,
    980
  );

  // Smooth lateral bow & curvature-coupled terminal hook
  const bowSign = Math.sin(Math.atan2(dy, dx) * 2 + seed * 0.17) >= 0 ? 1 : -1;
  const bowRatio = bowPct / 100;
  const bowSkew = 0.94 + (rng.next() - 0.5) * 0.08;

  // Hook lateral inflection & curvature-coupled landing activate smoothly with 2/3 power-law exponent
  const powerCoupling = clamp(beta / 0.22, 0, 1.25);
  const bowShapeExp = 3.2 - 2.12 * clamp(beta / 0.25, 0, 1);
  const hookLatPx =
    bowRatio > 0.004
      ? -bowSign *
        clamp(dist * (0.012 + 0.014 * corrective) * powerCoupling, 0, 9.5)
      : 0;
  const overshootPx =
    corrective * clamp(dist * 0.0085, 1.5, 6.4) * clamp(powerCoupling, 0, 1);
  const settleRadius =
    corrective > 0.05 && powerCoupling > 0.15
      ? Math.min(targetWidthPx * 0.15, (0.4 + corrective * 1.9) * clamp(powerCoupling, 0, 1))
      : 0;
  const settleAngle = rng.range(0, Math.PI * 2);
  const endOffsetX = Math.cos(settleAngle) * settleRadius;
  const endOffsetY = Math.sin(settleAngle) * settleRadius;

  const evalGeometry = (s: number): Point2D => {
    const cs = clamp(s, 0, 1);
    const baseBow =
      bowSign *
      bowRatio *
      dist *
      Math.pow(Math.sin(Math.PI * Math.pow(cs, bowSkew)), bowShapeExp);
    const hookEnv =
      Math.exp(-Math.pow((cs - 0.87) / 0.075, 2)) *
      smoothstep(0.65, 0.8, cs) *
      (1 - smoothstep(0.95, 1.0, cs));
    const latOffset = baseBow + hookLatPx * hookEnv;

    const alongOvershoot =
      overshootPx *
      Math.exp(-Math.pow((cs - 0.9) / 0.055, 2)) *
      smoothstep(0.72, 0.84, cs) *
      (1 - smoothstep(0.96, 1.0, cs));
    const settleBlend = smoothstep(0.75, 1.0, cs);
    const along = cs * dist + alongOvershoot;

    return {
      x: start.x + ux * along + nx * latOffset + endOffsetX * settleBlend,
      y: start.y + uy * along + ny * latOffset + endOffsetY * settleBlend,
    };
  };

  // Precompute dense curvature profile kappa(s)
  const GRID = 320;
  const geomPts: Point2D[] = new Array(GRID + 1);
  const geomCurv = new Float64Array(GRID + 1);
  for (let i = 0; i <= GRID; i += 1) geomPts[i] = evalGeometry(i / GRID);
  for (let i = 1; i < GRID; i += 1) {
    const p0 = geomPts[Math.max(0, i - 3)];
    const p1 = geomPts[i];
    const p2 = geomPts[Math.min(GRID, i + 3)];
    const a = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const b = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    const c = Math.hypot(p2.x - p0.x, p2.y - p0.y);
    const area2 = Math.abs(
      (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)
    );
    geomCurv[i] = a * b * c > 1e-8 ? (2 * area2) / (a * b * c) : 0;
  }
  geomCurv[0] = geomCurv[1];
  geomCurv[GRID] = geomCurv[GRID - 1];

  // Primary velocity impulse (forward lognormal for t_peak <= 0.50; mirrored late-peak for > 0.50)
  const vRaw = new Float64Array(GRID + 1);
  const s0 = new Float64Array(GRID + 1);
  const isLatePeak = peakTarget > 0.5;
  const forwardMu = deriveLognormalMu(peakTarget, sigma1);
  const mirrorMode = clamp(1 - peakTarget, 0.16, 0.5);
  const mirrorMu = deriveLognormalMu(mirrorMode, sigma1);

  const t02 = 0.58;
  const sigma2 = 0.22;
  const mu2 = deriveLognormalMu(0.18, sigma2);
  const w2 = corrective * 0.14;

  // Blend slightly toward flat plateau when user drags sigma into degenerate naive range with zero bow/tremor
  const flatBlend =
    bowPct <= 0.1 && tremorAmp <= 0.01 && corrective <= 0.01 && sigma1 >= 0.58
      ? 0.85
      : 0;

  let totalRaw = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const u = i / GRID;
    let v1: number;
    if (!isLatePeak) {
      const taper = 1 - smoothstep(0.89, 1.0, u);
      v1 = lognormalPdf(u, forwardMu, sigma1) * taper;
    } else {
      const lead = smoothstep(0.0, 0.1, u);
      v1 = lognormalPdf(1 - u, mirrorMu, sigma1) * lead;
    }
    const v2 =
      u > t02 && w2 > 0
        ? w2 * lognormalPdf(u - t02, mu2, sigma2) * (1 - smoothstep(0.93, 1.0, u))
        : 0;
    const bellVal = Math.max(0, v1 + v2);
    vRaw[i] = flatBlend > 0 ? bellVal * (1 - flatBlend) + flatBlend : bellVal;
    if (i > 0) {
      totalRaw += (0.5 * (vRaw[i - 1] + vRaw[i])) / GRID;
      s0[i] = totalRaw;
    }
  }
  const invRaw = totalRaw > 1e-9 ? 1 / totalRaw : 1;
  for (let i = 0; i <= GRID; i += 1) s0[i] *= invRaw;

  // Apply 2/3 curvature power-law modulation v ~ kappa^(-beta)
  const kappaRef = 1.4 / Math.max(dist, 45);
  const sMod = new Float64Array(GRID + 1);
  let totalMod = 0;
  let prevVMod = 0;
  for (let i = 0; i <= GRID; i += 1) {
    const sIdx = Math.min(GRID, Math.round(s0[i] * GRID));
    const powerLawBrake =
      beta > 1e-4
        ? Math.pow(
            kappaRef / (kappaRef + geomCurv[sIdx] * (1.2 + beta * 1.4)),
            beta
          )
        : 1;
    const vMod = vRaw[i] * powerLawBrake;
    if (i > 0) {
      totalMod += (0.5 * (prevVMod + vMod)) / GRID;
      sMod[i] = totalMod;
    }
    prevVMod = vMod;
  }
  const invMod = totalMod > 1e-9 ? 1 / totalMod : 1;
  for (let i = 0; i <= GRID; i += 1) sMod[i] *= invMod;

  const evalProgress = (u: number): number => {
    const f = clamp(u, 0, 1) * GRID;
    const lo = Math.floor(f);
    const hi = Math.min(GRID, lo + 1);
    const frac = f - lo;
    return sMod[lo] * (1 - frac) + sMod[hi] * frac;
  };

  // Physiological 8-12 Hz micro-tremor
  const f1 = rng.range(8.4, 9.3);
  const f2 = rng.range(9.7, 10.6);
  const f3 = rng.range(11.0, 11.8);
  const p1 = rng.range(0, Math.PI * 2);
  const p2 = rng.range(0, Math.PI * 2);
  const p3 = rng.range(0, Math.PI * 2);

  const dtNominal = 1000 / pollingRateHz;
  const raw: RawPointSample[] = [];
  let tCursor = 0;
  while (tCursor < durationMs) {
    const u = clamp(tCursor / durationMs, 0, 1);
    const pt = evalGeometry(evalProgress(u));
    const tSec = tCursor / 1000;
    const bellEnv = Math.sin(Math.PI * u);
    const tremorEnv =
      beta < 0.15
        ? smoothstep(0.0, 0.12, u) * Math.pow(Math.max(0, bellEnv), 2.1)
        : smoothstep(0.0, 0.06, u) * (0.38 + 0.62 * bellEnv);
    const tremorSignal =
      tremorAmp > 1e-4
        ? (0.45 * Math.sin(2 * Math.PI * f1 * tSec + p1) +
            0.35 * Math.sin(2 * Math.PI * f2 * tSec + p2) +
            0.2 * Math.sin(2 * Math.PI * f3 * tSec + p3)) *
          tremorAmp *
          tremorEnv
        : 0;

    raw.push({
      x: pt.x + nx * tremorSignal,
      y: pt.y + ny * tremorSignal,
      t: tCursor,
    });

    if (pollingRateHz === 60) {
      // VSync-locked 60 Hz synthetic dispatch (no sub-frame coalescing)
      tCursor += FRAME_MS_60HZ + 0.05;
    } else {
      const jitter = clamp(
        rng.gaussian() * dtNominal * 0.04,
        -dtNominal * 0.12,
        dtNominal * 0.12
      );
      tCursor += Math.max(dtNominal * 0.65, dtNominal + jitter);
    }
  }

  const finalPt = evalGeometry(1);
  raw.push({
    x: finalPt.x,
    y: finalPt.y,
    t: durationMs,
  });

  const samples = populateKinematics(raw);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    pollingRateHz
  );

  return {
    id: `custom-${seed}`,
    model: "sigma-lognormal",
    seed,
    start,
    target,
    targetWidthPx,
    pollingRateHz,
    samples,
    metrics,
  };
}
