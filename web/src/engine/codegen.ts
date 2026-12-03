import { deriveLognormalMu } from "./kinematics";
import type { CustomEngineParams } from "./types";

/**
 * Generates a self-contained, strongly-typed Python kinematics generator
 * matching the exact current Engine Sandbox parameter settings.
 */
export function generateCustomEnginePython(params: CustomEngineParams): string {
  const mu = deriveLognormalMu(params.peakTimingBias, params.sigma);
  return `from dataclasses import dataclass
import math
from typing import List, Tuple


@dataclass(frozen=True)
class KinematicConfig:
    sigma: float = ${params.sigma.toFixed(2)}
    peak_timing_bias: float = ${params.peakTimingBias.toFixed(2)}
    mu: float = ${mu.toFixed(4)}
    lateral_bow_pct: float = ${params.lateralBowPct.toFixed(1)}
    power_law_exponent: float = ${params.powerLawExponent.toFixed(2)}
    corrective_rate: float = ${params.correctiveRate.toFixed(2)}
    tremor_amp_px: float = ${params.tremorAmpPx.toFixed(2)}
    polling_rate_hz: int = ${params.pollingRateHz}


def lognormal_pdf(tau: float, mu: float, sigma: float) -> float:
    if tau <= 1e-6:
        return 0.0
    z = (math.log(tau) - mu) / sigma
    return math.exp(-0.5 * z * z) / (tau * sigma * math.sqrt(2.0 * math.pi))


def generate_reach(
    start: Tuple[float, float],
    target: Tuple[float, float],
    target_width_px: float = 32.0,
    cfg: KinematicConfig = KinematicConfig(),
) -> List[Tuple[float, float, float]]:
    dx, dy = target[0] - start[0], target[1] - start[1]
    dist = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux

    fitts_id = math.log2(dist / max(4.0, target_width_px) + 1.0)
    duration_ms = max(200.0, min(980.0, 88.0 + 114.0 * fitts_id))
    dt_ms = 1000.0 / cfg.polling_rate_hz
    steps = max(8, int(round(duration_ms / dt_ms)))

    # Integrate normalized velocity impulse with 2/3 curvature braking
    grid = 200
    v_grid = []
    for i in range(grid + 1):
        u = i / grid
        tau = u if cfg.peak_timing_bias <= 0.50 else max(1e-6, 1.0 - u)
        mu_eff = (
            cfg.mu
            if cfg.peak_timing_bias <= 0.50
            else math.log(max(0.16, 1.0 - cfg.peak_timing_bias)) + cfg.sigma ** 2
        )
        primary = lognormal_pdf(tau, mu_eff, cfg.sigma)
        corrective = (
            cfg.corrective_rate * 0.14 * lognormal_pdf(u - 0.58, math.log(0.18) + 0.0484, 0.22)
            if u > 0.58 and cfg.corrective_rate > 0.0
            else 0.0
        )
        # Curvature approximation along smooth bow
        curv = abs(math.sin(math.pi * u)) * (cfg.lateral_bow_pct / 100.0) * (math.pi ** 2 / dist)
        kappa_ref = 1.4 / max(dist, 45.0)
        brake = (kappa_ref / (kappa_ref + curv * 1.6)) ** cfg.power_law_exponent
        v_grid.append(max(0.0, (primary + corrective) * brake))

    cdf = [0.0]
    for i in range(1, grid + 1):
        cdf.append(cdf[-1] + 0.5 * (v_grid[i - 1] + v_grid[i]) / grid)
    total = max(1e-9, cdf[-1])
    cdf = [c / total for c in cdf]

    samples: List[Tuple[float, float, float]] = []
    bow_px = (cfg.lateral_bow_pct / 100.0) * dist
    for i in range(steps + 1):
        t_ms = min(duration_ms, i * dt_ms)
        u = t_ms / duration_ms
        idx = min(grid, int(round(u * grid)))
        s = cdf[idx]
        lat = bow_px * (math.sin(math.pi * s) ** 1.08)
        t_sec = t_ms / 1000.0
        tremor = cfg.tremor_amp_px * math.sin(math.pi * u) * (
            0.55 * math.sin(2.0 * math.pi * 9.4 * t_sec)
            + 0.45 * math.sin(2.0 * math.pi * 11.1 * t_sec)
        )
        x = start[0] + ux * (s * dist) + nx * (lat + tremor)
        y = start[1] + uy * (s * dist) + ny * (lat + tremor)
        samples.append((round(x, 2), round(y, 2), round(t_ms, 2)))
    return samples
`;
}

/**
 * Generates a self-contained, strongly-typed TypeScript kinematics generator
 * matching the exact current Engine Sandbox parameter settings.
 */
export function generateCustomEngineTypeScript(
  params: CustomEngineParams
): string {
  const mu = deriveLognormalMu(params.peakTimingBias, params.sigma);
  return `export interface KinematicConfig {
  sigma: number;
  peakTimingBias: number;
  mu: number;
  lateralBowPct: number;
  powerLawExponent: number;
  correctiveRate: number;
  tremorAmpPx: number;
  pollingRateHz: 60 | 125 | 500 | 1000;
}

export interface PointerSample {
  x: number;
  y: number;
  tMs: number;
}

export const CUSTOM_CONFIG: KinematicConfig = {
  sigma: ${params.sigma.toFixed(2)},
  peakTimingBias: ${params.peakTimingBias.toFixed(2)},
  mu: ${mu.toFixed(4)},
  lateralBowPct: ${params.lateralBowPct.toFixed(1)},
  powerLawExponent: ${params.powerLawExponent.toFixed(2)},
  correctiveRate: ${params.correctiveRate.toFixed(2)},
  tremorAmpPx: ${params.tremorAmpPx.toFixed(2)},
  pollingRateHz: ${params.pollingRateHz},
};

function lognormalPdf(tau: number, mu: number, sigma: number): number {
  if (tau <= 1e-6) return 0;
  const z = (Math.log(tau) - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (tau * sigma * Math.sqrt(2 * Math.PI));
}

export function generateCustomReach(
  start: { x: number; y: number },
  target: { x: number; y: number },
  targetWidthPx = 32,
  cfg: KinematicConfig = CUSTOM_CONFIG
): PointerSample[] {
  const dx = target.x - start.x;
  const dy = target.y - start.y;
  const dist = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / dist;
  const uy = dy / dist;
  const nx = -uy;
  const ny = ux;

  const fittsId = Math.log2(dist / Math.max(4, targetWidthPx) + 1);
  const durationMs = Math.max(200, Math.min(980, 88 + 114 * fittsId));
  const dtMs = 1000 / cfg.pollingRateHz;
  const steps = Math.max(8, Math.round(durationMs / dtMs));

  const grid = 200;
  const vGrid = new Float64Array(grid + 1);
  const cdf = new Float64Array(grid + 1);
  for (let i = 0; i <= grid; i += 1) {
    const u = i / grid;
    const tau = cfg.peakTimingBias <= 0.5 ? u : Math.max(1e-6, 1 - u);
    const muEff =
      cfg.peakTimingBias <= 0.5
        ? cfg.mu
        : Math.log(Math.max(0.16, 1 - cfg.peakTimingBias)) + cfg.sigma ** 2;
    const primary = lognormalPdf(tau, muEff, cfg.sigma);
    const corrective =
      u > 0.58 && cfg.correctiveRate > 0
        ? cfg.correctiveRate * 0.14 * lognormalPdf(u - 0.58, Math.log(0.18) + 0.0484, 0.22)
        : 0;
    const curv = Math.abs(Math.sin(Math.PI * u)) * (cfg.lateralBowPct / 100) * ((Math.PI * Math.PI) / dist);
    const kappaRef = 1.4 / Math.max(dist, 45);
    const brake = Math.pow(kappaRef / (kappaRef + curv * 1.6), cfg.powerLawExponent);
    vGrid[i] = Math.max(0, (primary + corrective) * brake);
    if (i > 0) {
      cdf[i] = cdf[i - 1] + (0.5 * (vGrid[i - 1] + vGrid[i])) / grid;
    }
  }
  const total = Math.max(1e-9, cdf[grid]);
  for (let i = 0; i <= grid; i += 1) cdf[i] /= total;

  const bowPx = (cfg.lateralBowPct / 100) * dist;
  const samples: PointerSample[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const tMs = Math.min(durationMs, i * dtMs);
    const u = tMs / durationMs;
    const s = cdf[Math.min(grid, Math.round(u * grid))];
    const lat = bowPx * Math.pow(Math.sin(Math.PI * s), 1.08);
    const tSec = tMs / 1000;
    const tremor =
      cfg.tremorAmpPx *
      Math.sin(Math.PI * u) *
      (0.55 * Math.sin(2 * Math.PI * 9.4 * tSec) +
        0.45 * Math.sin(2 * Math.PI * 11.1 * tSec));
    samples.push({
      x: Number((start.x + ux * (s * dist) + nx * (lat + tremor)).toFixed(2)),
      y: Number((start.y + uy * (s * dist) + ny * (lat + tremor)).toFixed(2)),
      tMs: Number(tMs.toFixed(2)),
    });
  }
  return samples;
}
`;
}
