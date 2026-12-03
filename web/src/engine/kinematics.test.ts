import { describe, expect, it } from "vitest";
import {
  computeLinearRegression,
  createFittsRingTargets,
  loadOptionalGoldenSamples,
  runAdversarialBenchmark,
  simulateAllModels,
  simulateHumanTyping,
  simulateLinearReach,
  simulateSigmaLognormalReach,
  simulateWindMouseReach,
} from "./kinematics";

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
