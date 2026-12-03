import { describe, expect, it } from "vitest";
import {
  analyzeCapturedReach,
  buildSpeedHeatSegments,
  computeHumanLikenessScore,
  computeLinearRegression,
  createFittsRingTargets,
  ENGINE_PRESETS,
  generateSampleHumanCapture,
  loadOptionalGoldenSamples,
  runAdversarialBenchmark,
  simulateAllModels,
  simulateCustomKinematics,
  simulateHumanTyping,
  simulateLinearReach,
  simulateSigmaLognormalReach,
  simulateWindMouseReach,
  velocityToHeatColor,
} from "./kinematics";
import {
  generateCustomEnginePython,
  generateCustomEngineTypeScript,
} from "./codegen";

describe("Neuromotor Pointer Kinematics Engine", () => {
  const start = { x: 140, y: 340 };
  const target = { x: 690, y: 155 };

  it("is strictly deterministic for identical seeds across all 3 models", () => {
    const a = simulateAllModels(start, target, 32, 500, 2025);
    const b = simulateAllModels(start, target, 32, 500, 2025);

    expect(a["sigma-lognormal"].metrics.tPeak).toBe(
      b["sigma-lognormal"].metrics.tPeak
    );
    expect(a["sigma-lognormal"].samples.length).toBe(
      b["sigma-lognormal"].samples.length
    );
    expect(a.windmouse.metrics.pathRatio).toBe(b.windmouse.metrics.pathRatio);
    expect(a.linear.metrics.durationMs).toBe(b.linear.metrics.durationMs);
  });

  it("produces human-like Sigma-Lognormal v4 kinematics passing all 5 biomechanical checks", () => {
    const reach = simulateSigmaLognormalReach(start, target, 32, 500, 4242);
    const { metrics } = reach;

    expect(metrics.tPeak).toBeGreaterThanOrEqual(0.28);
    expect(metrics.tPeak).toBeLessThanOrEqual(0.5);
    expect(metrics.pathRatio).toBeGreaterThan(1.008);
    expect(metrics.pathRatio).toBeLessThan(1.22);
    expect(metrics.lateralBowPct).toBeGreaterThan(2.0);
    expect(metrics.lateralBowPct).toBeLessThan(15.0);
    expect(metrics.samplesPerFrame).toBeGreaterThan(4.0);
    expect(metrics.tremorRatio).toBeGreaterThan(0.14);
    expect(metrics.powerLawCorr).toBeLessThan(-0.18);
    expect(metrics.detectorChecks.asymmetricBell).toBe(true);
    expect(metrics.detectorChecks.twoThirdsPowerLaw).toBe(true);
    expect(metrics.detectorChecks.curvatureBand).toBe(true);
    expect(metrics.detectorChecks.coalescedSubSamples).toBe(true);
    expect(metrics.detectorChecks.nonLinearVariance).toBe(true);
    expect(metrics.passCount).toBe(5);
    expect(metrics.botRiskVerdict).toBe("Human-Like");
  });

  it("scales HID sample density accurately across 125 Hz, 500 Hz, and 1,000 Hz", () => {
    const r125 = simulateSigmaLognormalReach(start, target, 32, 125, 9001);
    const r500 = simulateSigmaLognormalReach(start, target, 32, 500, 9001);
    const r1000 = simulateSigmaLognormalReach(start, target, 32, 1000, 9001);

    expect(r125.samples.length).toBeLessThan(r500.samples.length);
    expect(r500.samples.length).toBeLessThan(r1000.samples.length);
    expect(r125.metrics.samplesPerFrame).toBeGreaterThan(1.8);
    expect(r500.metrics.samplesPerFrame).toBeGreaterThan(6.5);
    expect(r1000.metrics.samplesPerFrame).toBeGreaterThan(13.0);
  });

  it("flags Linear Robot as synthetic with zero bow and flat speed", () => {
    const reach = simulateLinearReach(start, target, 32, 500, 4242);
    const { metrics } = reach;

    expect(metrics.pathRatio).toBeCloseTo(1.0, 4);
    expect(metrics.lateralBowPct).toBeCloseTo(0, 4);
    expect(metrics.velocityCv).toBeLessThan(0.05);
    expect(metrics.detectorChecks.asymmetricBell).toBe(false);
    expect(metrics.detectorChecks.twoThirdsPowerLaw).toBe(false);
    expect(metrics.detectorChecks.curvatureBand).toBe(false);
    expect(metrics.detectorChecks.coalescedSubSamples).toBe(false);
    expect(metrics.passCount).toBe(0);
    expect(metrics.botRiskVerdict).toBe("Synthetic Flag");
  });

  it("differentiates WindMouse random walk from Sigma-Lognormal human kinematics", () => {
    const wind = simulateWindMouseReach(start, target, 32, 500, 4242);
    const human = simulateSigmaLognormalReach(start, target, 32, 500, 4242);

    expect(wind.metrics.passCount).toBeLessThan(human.metrics.passCount);
    expect(wind.metrics.detectorChecks.coalescedSubSamples).toBe(false);
  });

  it("builds a valid ISO 9241-9 8-target Fitts ring with opposite traversal order", () => {
    const ring = createFittsRingTargets();
    expect(ring.targets).toHaveLength(8);
    expect(ring.sequence).toHaveLength(9);
    expect(ring.sequence[0]).toBe(0);
    expect(ring.sequence[1]).toBe(4);
  });

  it("handles missing optional golden-samples.json gracefully", () => {
    expect(() => loadOptionalGoldenSamples()).not.toThrow();
  });
});

describe("Human Keystroke Dynamics Engine", () => {
  it("simulates 1/f typing with dwell, rollover overlap, and QWERTY typo self-correction", () => {
    const phrase = "Neuromotor kinematics outperform naive scripting.";
    const sim = simulateHumanTyping(phrase, {
      seed: 1337,
      targetWpm: 88,
      includeTypos: true,
    });

    expect(sim.events.length).toBeGreaterThan(phrase.length);
    const finalText = sim.events[sim.events.length - 1].displayTextAfter;
    expect(finalText).toBe(phrase);

    expect(sim.metrics.wpm).toBeGreaterThan(40);
    expect(sim.metrics.wpm).toBeLessThan(150);
    expect(sim.metrics.ikiCv).toBeGreaterThan(0.15);
    expect(sim.metrics.dwellMeanMs).toBeGreaterThan(45);
    expect(sim.metrics.dwellMeanMs).toBeLessThan(140);
    expect(sim.metrics.typoCount).toBeGreaterThanOrEqual(1);
    expect(sim.events.some((e) => e.isBackspace)).toBe(true);
    expect(sim.events.some((e) => e.rolloverMs > 0)).toBe(true);
  });

  it("produces zero typos when includeTypos is disabled", () => {
    const phrase = "Zero typo test sequence.";
    const sim = simulateHumanTyping(phrase, {
      seed: 505,
      targetWpm: 80,
      includeTypos: false,
    });

    expect(sim.metrics.typoCount).toBe(0);
    expect(sim.events).toHaveLength(phrase.length);
    expect(sim.events[sim.events.length - 1].displayTextAfter).toBe(phrase);
  });
});

describe("Adversarial Benchmark & Fitts Regression", () => {
  it("computes accurate OLS regression R^2 for linear series", () => {
    const stats = computeLinearRegression([1, 2, 3, 4, 5], [200, 310, 420, 530, 640]);
    expect(stats.slopeMsPerBit).toBeCloseTo(110, 5);
    expect(stats.interceptMs).toBeCloseTo(90, 5);
    expect(stats.rSquared).toBeCloseTo(1.0, 5);
  });

  it("runs a 30-reach stratified benchmark separating Sigma-Lognormal v4 from synthetic baselines", () => {
    const report = runAdversarialBenchmark(30, 500, 7331);
    expect(report.scatterPoints).toHaveLength(90);

    const human = report.summaries["sigma-lognormal"];
    const wind = report.summaries.windmouse;
    const linear = report.summaries.linear;

    expect(human.verdict).toBe("Human-Like");
    expect(human.meanDetectorPasses).toBeGreaterThanOrEqual(4.5);
    expect(human.tPeakInBandPct).toBeGreaterThanOrEqual(90);
    expect(human.fitts.rSquared).toBeGreaterThan(0.85);
    expect(human.nonLinkabilityScore).toBeGreaterThan(linear.nonLinkabilityScore);

    expect(linear.verdict).toBe("Synthetic Flag");
    expect(linear.meanDetectorPasses).toBeLessThan(1.0);
    expect(wind.meanDetectorPasses).toBeLessThan(human.meanDetectorPasses);
  });
});

describe("Speed Heat Trail, Human Capture & Custom Engine Sandbox", () => {
  const start = { x: 132, y: 342 };
  const target = { x: 706, y: 158 };

  it("encodes normalized velocity into smooth scientific heatmap hex colors and SVG segments", () => {
    const cLow = velocityToHeatColor(0);
    const cMid = velocityToHeatColor(0.5);
    const cPeak = velocityToHeatColor(1);

    expect(cLow).toBe("#475569");
    expect(cMid).toMatch(/^#[0-9a-f]{6}$/);
    expect(cPeak).toBe("#fbbf24");
    expect(cLow).not.toBe(cMid);
    expect(cMid).not.toBe(cPeak);

    const reach = simulateSigmaLognormalReach(start, target, 32, 500, 4242);
    const segments = buildSpeedHeatSegments(
      reach.samples,
      reach.metrics.durationMs,
      reach.metrics.peakSpeedPxPerSec,
      120
    );
    expect(segments.length).toBeGreaterThan(20);
    const distinctColors = new Set(segments.map((s) => s.color));
    expect(distinctColors.size).toBeGreaterThan(8);
  });

  it("computes calibrated 0-100 Human-Likeness Scores separating human, WindMouse, and linear models", () => {
    const bundle = simulateAllModels(start, target, 36, 500, 4242);
    const humanScore = computeHumanLikenessScore(bundle["sigma-lognormal"].metrics);
    const windScore = computeHumanLikenessScore(bundle.windmouse.metrics);
    const linearScore = computeHumanLikenessScore(bundle.linear.metrics);

    expect(humanScore).toBeGreaterThanOrEqual(85);
    expect(linearScore).toBeLessThanOrEqual(15);
    expect(humanScore).toBeGreaterThan(windScore);
    expect(windScore).toBeGreaterThan(linearScore);
  });

  it("evaluates deterministic Sample Human Hand captures through the live pointer pipeline", () => {
    const sample = generateSampleHumanCapture(start, target, 36, 0);
    expect(sample.source).toBe("sample-hand");
    expect(sample.estimatedHz).toBeGreaterThanOrEqual(350);
    expect(sample.metrics.passCount).toBeGreaterThanOrEqual(4);
    expect(sample.metrics.botRiskVerdict).toBe("Human-Like");
    expect(sample.humanLikenessScore).toBeGreaterThanOrEqual(82);

    const reanalyzed = analyzeCapturedReach(
      sample.samples.map((s) => ({ x: s.x, y: s.y, t: s.t + 1000 })),
      sample.start,
      sample.target,
      36
    );
    expect(reanalyzed.metrics.passCount).toBe(sample.metrics.passCount);
  });

  it("evaluates Engine Sandbox presets accurately and reflects parameter tweaks in generated Python/TS code", () => {
    const byId = Object.fromEntries(ENGINE_PRESETS.map((p) => [p.id, p]));

    const balanced = simulateCustomKinematics(start, target, byId["balanced-v4"].params, 32, 4242);
    expect(balanced.metrics.passCount).toBe(5);
    expect(balanced.metrics.botRiskVerdict).toBe("Human-Like");

    const artist = simulateCustomKinematics(start, target, byId["precision-artist"].params, 32, 4242);
    expect(artist.metrics.passCount).toBe(5);
    expect(artist.metrics.botRiskVerdict).toBe("Human-Like");

    const fatigued = simulateCustomKinematics(start, target, byId["fatigued-late-night"].params, 32, 4242);
    expect(fatigued.metrics.passCount).toBeGreaterThanOrEqual(4);
    expect(fatigued.metrics.botRiskVerdict).toBe("Human-Like");

    const naive = simulateCustomKinematics(start, target, byId["naive-linear"].params, 32, 4242);
    expect(naive.metrics.passCount).toBe(0);
    expect(naive.metrics.botRiskVerdict).toBe("Synthetic Flag");

    const wind = simulateCustomKinematics(start, target, byId["spring-windmouse"].params, 32, 4242);
    expect(wind.metrics.botRiskVerdict).toBe("Synthetic Flag");

    // Verify individual parameter toggles flip their corresponding physiological checks
    const noBrake = simulateCustomKinematics(
      start,
      target,
      { ...byId["balanced-v4"].params, powerLawExponent: 0 },
      32,
      4242
    );
    expect(noBrake.metrics.detectorChecks.twoThirdsPowerLaw).toBe(false);

    const lowHz = simulateCustomKinematics(
      start,
      target,
      { ...byId["balanced-v4"].params, pollingRateHz: 60 },
      32,
      4242
    );
    expect(lowHz.metrics.detectorChecks.coalescedSubSamples).toBe(false);

    const pyCode = generateCustomEnginePython(byId["precision-artist"].params);
    const tsCode = generateCustomEngineTypeScript(byId["precision-artist"].params);
    expect(pyCode).toContain("polling_rate_hz: int = 1000");
    expect(pyCode).toContain("sigma: float = 0.23");
    expect(tsCode).toContain("pollingRateHz: 1000");
    expect(tsCode).toContain("sigma: 0.23");
  });
});
