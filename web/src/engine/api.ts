import {
  computeTrajectoryMetrics,
  populateKinematics,
  runAdversarialBenchmark,
  simulateAllModels,
  simulateHumanTyping,
} from "./kinematics";
import type {
  BenchmarkReport,
  KeystrokeSimulation,
  ModelId,
  Point2D,
  PollingRateHz,
  ReachBundle,
  SimulatedReach,
} from "./types";
import { DEFAULT_TARGET_WIDTH, MODEL_ORDER } from "./types";

const DEFAULT_API_BASE = "http://127.0.0.1:8780/api";

export interface BackendHealth {
  connected: boolean;
  engineLabel: string;
  version?: string;
  endpoint: string;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 1100
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...init,
      signal: controller.signal,
    });
  } finally {
    window.clearTimeout(timer);
  }
}

/**
 * Probes local `human-kinematics lab` Python API at 127.0.0.1:8780/api/health.
 * Silently falls back to standalone browser simulation if offline.
 */
export async function probeBackendHealth(
  apiBase = DEFAULT_API_BASE
): Promise<BackendHealth> {
  if (import.meta.env.MODE === "test") {
    return {
      connected: false,
      engineLabel: "Browser Simulation",
      endpoint: apiBase,
    };
  }

  try {
    const res = await fetchWithTimeout(`${apiBase}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as {
      status?: string;
      version?: string;
      engine?: string;
    };
    return {
      connected: true,
      engineLabel: data.engine ?? "Live Python API",
      version: data.version,
      endpoint: apiBase,
    };
  } catch {
    return {
      connected: false,
      engineLabel: "Browser Simulation",
      endpoint: apiBase,
    };
  }
}

interface RawApiPoint {
  x: number;
  y: number;
  t?: number;
  t_ms?: number;
}

function normalizeApiTrajectory(
  payload: unknown,
  model: ModelId,
  start: Point2D,
  target: Point2D,
  targetWidthPx: number,
  pollingRateHz: PollingRateHz,
  seed: number
): SimulatedReach | null {
  if (!payload || typeof payload !== "object") return null;
  const obj = payload as {
    samples?: RawApiPoint[];
    points?: RawApiPoint[];
  };
  const list = obj.samples ?? obj.points;
  if (!Array.isArray(list) || list.length < 4) return null;

  const rawSamples = list.map((pt, idx) => ({
    x: Number(pt.x),
    y: Number(pt.y),
    t: Number(pt.t ?? pt.t_ms ?? idx * (1000 / pollingRateHz)),
  }));
  if (rawSamples.some((p) => Number.isNaN(p.x) || Number.isNaN(p.y))) {
    return null;
  }

  const samples = populateKinematics(rawSamples);
  const metrics = computeTrajectoryMetrics(
    samples,
    start,
    target,
    targetWidthPx,
    pollingRateHz
  );
  return {
    id: `${model}-py-${seed}`,
    model,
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
 * Generates all 3 model reaches via Python API when connected, or seamlessly
 * falls back to the standalone deterministic browser engine.
 */
export async function fetchOrSimulateReachBundle(
  start: Point2D,
  target: Point2D,
  options: {
    targetWidthPx?: number;
    pollingRateHz: PollingRateHz;
    seed: number;
    useLiveApi: boolean;
    apiBase?: string;
  }
): Promise<{ bundle: ReachBundle; source: "browser" | "python-api" }> {
  const targetWidthPx = options.targetWidthPx ?? DEFAULT_TARGET_WIDTH;
  const fallback = simulateAllModels(
    start,
    target,
    targetWidthPx,
    options.pollingRateHz,
    options.seed
  );

  if (!options.useLiveApi) {
    return { bundle: fallback, source: "browser" };
  }

  const apiBase = options.apiBase ?? DEFAULT_API_BASE;
  try {
    const res = await fetchWithTimeout(
      `${apiBase}/trajectory`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start,
          target,
          target_width: targetWidthPx,
          polling_rate_hz: options.pollingRateHz,
          seed: options.seed,
          models: MODEL_ORDER,
        }),
      },
      1800
    );
    if (!res.ok) {
      return { bundle: fallback, source: "browser" };
    }
    const json = (await res.json()) as Record<string, unknown>;
    const merged: ReachBundle = { ...fallback };
    let usedAny = false;

    for (const model of MODEL_ORDER) {
      const candidate = json[model] ?? (model === "sigma-lognormal" ? json.human ?? json : null);
      const parsed = normalizeApiTrajectory(
        candidate,
        model,
        start,
        target,
        targetWidthPx,
        options.pollingRateHz,
        options.seed
      );
      if (parsed) {
        merged[model] = parsed;
        usedAny = true;
      }
    }

    return {
      bundle: merged,
      source: usedAny ? "python-api" : "browser",
    };
  } catch {
    return { bundle: fallback, source: "browser" };
  }
}

export async function fetchOrSimulateKeystrokes(
  text: string,
  options: {
    seed: number;
    targetWpm: number;
    includeTypos: boolean;
    useLiveApi: boolean;
    apiBase?: string;
  }
): Promise<{ simulation: KeystrokeSimulation; source: "browser" | "python-api" }> {
  const local = simulateHumanTyping(text, {
    seed: options.seed,
    targetWpm: options.targetWpm,
    includeTypos: options.includeTypos,
  });

  if (!options.useLiveApi) {
    return { simulation: local, source: "browser" };
  }

  const apiBase = options.apiBase ?? DEFAULT_API_BASE;
  try {
    const res = await fetchWithTimeout(
      `${apiBase}/keystrokes`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          seed: options.seed,
          target_wpm: options.targetWpm,
          include_typos: options.includeTypos,
        }),
      },
      1800
    );
    if (!res.ok) return { simulation: local, source: "browser" };
    const data = (await res.json()) as Partial<KeystrokeSimulation>;
    if (Array.isArray(data.events) && data.events.length > 0 && data.metrics) {
      return {
        simulation: {
          ...local,
          events: data.events,
          metrics: data.metrics,
        },
        source: "python-api",
      };
    }
    return { simulation: local, source: "browser" };
  } catch {
    return { simulation: local, source: "browser" };
  }
}

export async function fetchOrRunBenchmark(options: {
  reachesPerModel: number;
  pollingRateHz: PollingRateHz;
  seed: number;
  useLiveApi: boolean;
  apiBase?: string;
}): Promise<BenchmarkReport> {
  const local = runAdversarialBenchmark(
    options.reachesPerModel,
    options.pollingRateHz,
    options.seed
  );

  if (!options.useLiveApi) {
    return local;
  }

  const apiBase = options.apiBase ?? DEFAULT_API_BASE;
  try {
    const res = await fetchWithTimeout(
      `${apiBase}/benchmark?reaches=${options.reachesPerModel}&polling_rate_hz=${options.pollingRateHz}&seed=${options.seed}`,
      { method: "GET", headers: { Accept: "application/json" } },
      3500
    );
    if (!res.ok) return local;
    const data = (await res.json()) as Partial<BenchmarkReport>;
    if (data.summaries && Array.isArray(data.scatterPoints) && data.scatterPoints.length > 0) {
      return {
        ...local,
        ...data,
        source: "python-api",
      } as BenchmarkReport;
    }
    return local;
  } catch {
    return local;
  }
}
