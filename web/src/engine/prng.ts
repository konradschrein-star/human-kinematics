export interface SeededRng {
  /** Uniform float in [0, 1) */
  next: () => number;
  /** Standard normal N(0, 1) */
  gaussian: () => number;
  /** Uniform float in [min, max) */
  range: (min: number, max: number) => number;
  /** Uniform integer in [min, max] inclusive */
  int: (min: number, max: number) => number;
  /** Pick one element deterministically */
  choice: <T>(items: readonly T[]) => T;
}

/**
 * Mulberry32 deterministic PRNG for reproducible neuromotor simulations.
 */
export function createRng(seed: number): SeededRng {
  let state = (seed >>> 0) || 0x9e3779b9;
  let spareNormal: number | null = null;

  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const gaussian = (): number => {
    if (spareNormal !== null) {
      const value = spareNormal;
      spareNormal = null;
      return value;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = next();
    while (v <= 1e-12) v = next();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    spareNormal = z1;
    return z0;
  };

  const range = (min: number, max: number): number => min + (max - min) * next();

  const int = (min: number, max: number): number =>
    Math.floor(range(min, max + 1));

  const choice = <T,>(items: readonly T[]): T =>
    items[Math.floor(next() * items.length) % items.length];

  return { next, gaussian, range, int, choice };
}

/**
 * Voss-McCartney multi-octave 1/f pink-noise sequence generator.
 * Produces naturally autocorrelated neuromotor rhythm fluctuations.
 */
export function createPinkNoiseSequence(
  length: number,
  seed: number,
  octaves = 5
): number[] {
  const rng = createRng(seed ^ 0x51f15e1d);
  const rows = new Float64Array(octaves);
  for (let i = 0; i < octaves; i += 1) {
    rows[i] = rng.gaussian();
  }

  const raw: number[] = [];
  for (let step = 0; step < length; step += 1) {
    if (step > 0) {
      let changed = step ^ (step - 1);
      for (let bit = 0; bit < octaves; bit += 1) {
        if ((changed & 1) === 1) {
          rows[bit] = rng.gaussian();
        }
        changed >>= 1;
      }
    }
    let sum = 0;
    for (let i = 0; i < octaves; i += 1) {
      sum += rows[i];
    }
    raw.push(sum / Math.sqrt(octaves));
  }

  // Zero-mean, unit-SD normalization for predictable downstream scaling
  const mean = raw.reduce((acc, v) => acc + v, 0) / Math.max(1, raw.length);
  const variance =
    raw.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, raw.length);
  const sd = Math.sqrt(variance) || 1;
  return raw.map((v) => (v - mean) / sd);
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
