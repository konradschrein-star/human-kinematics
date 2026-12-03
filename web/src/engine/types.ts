export type ModelId = "sigma-lognormal" | "windmouse" | "linear";
export type ViewMode = ModelId | "overlay";
export type PollingRateHz = 60 | 125 | 500 | 1000;
export type LabTab =
  | "pointer"
  | "keystrokes"
  | "benchmark"
  | "capture"
  | "sandbox";

export interface Point2D {
  x: number;
  y: number;
}

export interface RawPointerSample {
  x: number;
  y: number;
  /** Elapsed milliseconds */
  t: number;
}

export interface SpeedHeatSegment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  speed: number;
  normalizedSpeed: number;
  color: string;
}

export interface CustomEngineParams {
  /** Lognormal impulse skew sigma (typical human 0.22-0.34) */
  sigma: number;
  /** Normalized peak velocity time target in [0.18, 0.78]; derives mu = ln(tPeak) + sigma^2 */
  peakTimingBias: number;
  /** Peak perpendicular bow amplitude as % of chord length */
  lateralBowPct: number;
  /** 2/3 power-law curvature braking exponent beta in v ~ kappa^(-beta) */
  powerLawExponent: number;
  /** Meyer corrective submovement & terminal overshoot strength in [0, 1] */
  correctiveRate: number;
  /** Physiological 8-12 Hz micro-tremor amplitude in px */
  tremorAmpPx: number;
  /** Hardware USB HID polling rate in Hz */
  pollingRateHz: PollingRateHz;
}

export type EnginePresetId =
  | "naive-linear"
  | "spring-windmouse"
  | "balanced-v4"
  | "precision-artist"
  | "fatigued-late-night";

export interface EnginePreset {
  id: EnginePresetId;
  label: string;
  description: string;
  params: CustomEngineParams;
}

export interface CapturedReachEvaluation {
  id: string;
  label: string;
  source: "live-mouse" | "sample-hand";
  start: Point2D;
  target: Point2D;
  targetWidthPx: number;
  estimatedHz: number;
  samples: TrajectorySample[];
  metrics: TrajectoryMetrics;
  humanLikenessScore: number;
}

export interface TrajectorySample {
  x: number;
  y: number;
  /** Elapsed milliseconds since movement onset */
  t: number;
  /** Instantaneous X velocity in px/s */
  vx: number;
  /** Instantaneous Y velocity in px/s */
  vy: number;
  /** Instantaneous tangential speed in px/s */
  speed: number;
  /** Local geometric curvature (1/px) */
  curvature: number;
  /** 60 Hz browser display frame bucket index */
  coalescedFrame: number;
  /** True when coalesced within a 60 Hz frame rather than the frame-end event */
  isCoalescedSubsample: boolean;
}

export interface DetectorChecks {
  asymmetricBell: boolean;
  twoThirdsPowerLaw: boolean;
  curvatureBand: boolean;
  coalescedSubSamples: boolean;
  nonLinearVariance: boolean;
}

export type BotRiskVerdict = "Human-Like" | "Borderline" | "Synthetic Flag";

export interface TrajectoryMetrics {
  distancePx: number;
  pathLengthPx: number;
  pathRatio: number;
  durationMs: number;
  /** Normalized peak velocity time in [0, 1] */
  tPeak: number;
  peakSpeedPxPerSec: number;
  meanSpeedPxPerSec: number;
  /** Signed peak perpendicular deviation from chord in px */
  lateralBowPx: number;
  /** Peak absolute lateral bow as % of chord distance */
  lateralBowPct: number;
  /** Point on trajectory with maximum perpendicular deviation */
  bowPoint: Point2D;
  /** Projection of bowPoint onto the straight start->target chord */
  bowChordPoint: Point2D;
  /** Fitts Index of Difficulty in bits: log2(D / W + 1) */
  fittsIdBits: number;
  /** Fraction of high-frequency residual power inside 8-12 Hz band */
  tremorRatio: number;
  /** Log-log curvature-speed coupling slope (ideal human near -0.33) */
  powerLawCorr: number;
  /** Velocity coefficient of variation std(v)/mean(v) */
  velocityCv: number;
  /** Final Euclidean landing error relative to target center in px */
  landingErrorPx: number;
  sampleCount: number;
  coalescedFrameCount: number;
  samplesPerFrame: number;
  pollingRateHz: PollingRateHz;
  detectorChecks: DetectorChecks;
  passCount: number;
  botRiskVerdict: BotRiskVerdict;
}

export interface SimulatedReach {
  id: string;
  model: ModelId;
  seed: number;
  start: Point2D;
  target: Point2D;
  targetWidthPx: number;
  pollingRateHz: PollingRateHz;
  samples: TrajectorySample[];
  metrics: TrajectoryMetrics;
}

export type ReachBundle = Record<ModelId, SimulatedReach>;

export interface KeystrokeEvent {
  id: number;
  key: string;
  expectedChar: string;
  downMs: number;
  upMs: number;
  dwellMs: number;
  ikiMs: number;
  /** Positive milliseconds when next/this key overlaps previous key hold */
  rolloverMs: number;
  isTypo: boolean;
  isBackspace: boolean;
  hand: "L" | "R" | "Space";
  displayTextAfter: string;
}

export interface KeystrokeMetrics {
  wpm: number;
  ikiMeanMs: number;
  ikiSdMs: number;
  ikiCv: number;
  dwellMeanMs: number;
  rolloverPct: number;
  typoRatePct: number;
  totalDurationMs: number;
  pinkNoiseLag1Corr: number;
  keystrokeCount: number;
  typoCount: number;
}

export interface KeystrokeSimulation {
  inputText: string;
  seed: number;
  targetWpm: number;
  includeTypos: boolean;
  events: KeystrokeEvent[];
  metrics: KeystrokeMetrics;
}

export interface FittsScatterPoint {
  model: ModelId;
  reachIndex: number;
  fittsIdBits: number;
  durationMs: number;
  distancePx: number;
  targetWidthPx: number;
  pathRatio: number;
  tPeak: number;
  lateralBowPct: number;
}

export interface RegressionStats {
  slopeMsPerBit: number;
  interceptMs: number;
  rSquared: number;
  throughputBitsPerSec: number;
}

export interface ModelBenchmarkSummary {
  model: ModelId;
  reachCount: number;
  pathRatioMean: number;
  pathRatioSd: number;
  tPeakMean: number;
  tPeakSd: number;
  tPeakInBandPct: number;
  lateralBowMeanPct: number;
  lateralBowSdPct: number;
  powerLawPassPct: number;
  coalescedPassPct: number;
  samplesPerFrameMean: number;
  meanDetectorPasses: number;
  fullPassRatePct: number;
  /** Cross-trial kinematic variability index (0-100, higher = lower template linkability) */
  nonLinkabilityScore: number;
  fitts: RegressionStats;
  verdict: BotRiskVerdict;
}

export interface BenchmarkReport {
  seed: number;
  pollingRateHz: PollingRateHz;
  reachesPerModel: number;
  source: "browser" | "python-api";
  summaries: Record<ModelId, ModelBenchmarkSummary>;
  scatterPoints: FittsScatterPoint[];
}

export interface GoldenSamplesPayload {
  version?: string;
  reaches?: Partial<Record<ModelId, SimulatedReach>>;
  benchmark?: BenchmarkReport;
}

export interface ModelVisualSpec {
  id: ModelId;
  label: string;
  shortLabel: string;
  stroke: string;
  strokeSoft: string;
  dashArray?: string;
  badgeClass: string;
  description: string;
}

export const STAGE_WIDTH = 840;
export const STAGE_HEIGHT = 500;
export const DEFAULT_TARGET_WIDTH = 32;

export const MODEL_ORDER: ModelId[] = ["sigma-lognormal", "windmouse", "linear"];

export const MODEL_SPECS: Record<ModelId, ModelVisualSpec> = {
  "sigma-lognormal": {
    id: "sigma-lognormal",
    label: "Sigma-Lognormal (Human v4)",
    shortLabel: "Sigma-Lognormal v4",
    stroke: "#818cf8",
    strokeSoft: "rgba(99, 102, 241, 0.16)",
    badgeClass: "border-indigo-500/40 bg-indigo-500/12 text-indigo-300",
    description:
      "Plamondon asymmetric lognormal impulse, 2/3 power-law curvature braking, corrective submovement, 8-12 Hz micro-tremor, and HID coalescing.",
  },
  windmouse: {
    id: "windmouse",
    label: "WindMouse (Naive)",
    shortLabel: "WindMouse",
    stroke: "rgba(245, 158, 11, 0.82)",
    strokeSoft: "rgba(245, 158, 11, 0.12)",
    badgeClass: "border-amber-500/30 bg-amber-500/10 text-amber-300/90",
    description:
      "Gravity-and-wind iterative random walk with clipped step velocity and uncorrelated directional jitter.",
  },
  linear: {
    id: "linear",
    label: "Linear Robot",
    shortLabel: "Linear Robot",
    stroke: "#71717a",
    strokeSoft: "rgba(113, 113, 122, 0.12)",
    dashArray: "5 4",
    badgeClass: "border-zinc-700 bg-zinc-800/80 text-zinc-300",
    description:
      "Constant-velocity straight chord interpolation with zero curvature and uniform 60 Hz frame dispatch.",
  },
};
