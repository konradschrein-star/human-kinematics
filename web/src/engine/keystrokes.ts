import { clamp, createPinkNoiseSequence, createRng } from "./prng";
import type {
  KeystrokeEvent,
  KeystrokeMetrics,
  KeystrokeSimulation,
} from "./types";

const LEFT_HAND_KEYS = new Set(
  "qwertasdfgzxcvb12345`~!@#$%".split("")
);

const FINGER_GROUPS: Record<string, number> = {
  q: 0, a: 0, z: 0, "1": 0,
  w: 1, s: 1, x: 1, "2": 1,
  e: 2, d: 2, c: 2, "3": 2,
  r: 3, f: 3, v: 3, t: 3, g: 3, b: 3, "4": 3, "5": 3,
  y: 4, h: 4, n: 4, u: 4, j: 4, m: 4, "6": 4, "7": 4,
  i: 5, k: 5, ",": 5, "8": 5,
  o: 6, l: 6, ".": 6, "9": 6,
  p: 7, ";": 7, "/": 7, "0": 7, "-": 7,
};

const QWERTY_ADJACENCY: Record<string, readonly string[]> = {
  q: ["w", "a"],
  w: ["q", "e", "s", "a"],
  e: ["w", "r", "d", "s"],
  r: ["e", "t", "f", "d"],
  t: ["r", "y", "g", "f"],
  y: ["t", "u", "h", "g"],
  u: ["y", "i", "j", "h"],
  i: ["u", "o", "k", "j"],
  o: ["i", "p", "l", "k"],
  p: ["o", "l"],
  a: ["q", "w", "s", "z"],
  s: ["a", "w", "e", "d", "x", "z"],
  d: ["s", "e", "r", "f", "c", "x"],
  f: ["d", "r", "t", "g", "v", "c"],
  g: ["f", "t", "y", "h", "b", "v"],
  h: ["g", "y", "u", "j", "n", "b"],
  j: ["h", "u", "i", "k", "m", "n"],
  k: ["j", "i", "o", "l", "m"],
  l: ["k", "o", "p"],
  z: ["a", "s", "x"],
  x: ["z", "s", "d", "c"],
  c: ["x", "d", "f", "v"],
  v: ["c", "f", "g", "b"],
  b: ["v", "g", "h", "n"],
  n: ["b", "h", "j", "m"],
  m: ["n", "j", "k"],
};

function classifyHand(char: string): "L" | "R" | "Space" {
  if (char === " " || char === "Space") return "Space";
  return LEFT_HAND_KEYS.has(char.toLowerCase()) ? "L" : "R";
}

function lag1Autocorrelation(values: number[]): number {
  if (values.length < 4) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  let num = 0;
  let den = 0;
  for (let i = 0; i < values.length; i += 1) {
    const d = values[i] - mean;
    den += d * d;
    if (i > 0) {
      num += d * (values[i - 1] - mean);
    }
  }
  return den > 1e-9 ? num / den : 0;
}

export function computeKeystrokeMetrics(
  events: KeystrokeEvent[],
  inputText: string
): KeystrokeMetrics {
  if (events.length === 0) {
    return {
      wpm: 0,
      ikiMeanMs: 0,
      ikiSdMs: 0,
      ikiCv: 0,
      dwellMeanMs: 0,
      rolloverPct: 0,
      typoRatePct: 0,
      totalDurationMs: 0,
      pinkNoiseLag1Corr: 0,
      keystrokeCount: 0,
      typoCount: 0,
    };
  }

  const ikis = events.slice(1).map((e) => e.ikiMs);
  const dwells = events.map((e) => e.dwellMs);
  const ikiMeanMs =
    ikis.length > 0 ? ikis.reduce((a, b) => a + b, 0) / ikis.length : 0;
  const ikiVar =
    ikis.length > 0
      ? ikis.reduce((acc, v) => acc + (v - ikiMeanMs) ** 2, 0) / ikis.length
      : 0;
  const ikiSdMs = Math.sqrt(ikiVar);
  const ikiCv = ikiMeanMs > 0 ? ikiSdMs / ikiMeanMs : 0;
  const dwellMeanMs = dwells.reduce((a, b) => a + b, 0) / dwells.length;

  const rolloverCount = events.slice(1).filter((e) => e.rolloverMs > 0).length;
  const rolloverPct =
    events.length > 1 ? (rolloverCount / (events.length - 1)) * 100 : 0;

  const typoCount = events.filter((e) => e.isTypo).length;
  const typoRatePct =
    inputText.length > 0 ? (typoCount / inputText.length) * 100 : 0;

  const totalDurationMs = Math.max(
    1,
    events[events.length - 1].upMs - events[0].downMs
  );
  const words = Math.max(1, inputText.length / 5);
  const wpm = words / (totalDurationMs / 60000);

  return {
    wpm,
    ikiMeanMs,
    ikiSdMs,
    ikiCv,
    dwellMeanMs,
    rolloverPct,
    typoRatePct,
    totalDurationMs,
    pinkNoiseLag1Corr: lag1Autocorrelation(ikis),
    keystrokeCount: events.length,
    typoCount,
  };
}

export interface KeystrokeSimOptions {
  seed?: number;
  targetWpm?: number;
  includeTypos?: boolean;
}

/**
 * Simulates human keystroke dynamics with 1/f pink-noise IKI cadence,
 * hand-alternation digraph speedup, N-key rollover overlap, realistic dwell,
 * and QWERTY-adjacency typos with self-correction via Backspace.
 */
export function simulateHumanTyping(
  rawText: string,
  options: KeystrokeSimOptions = {}
): KeystrokeSimulation {
  const inputText = rawText.trim().length > 0
    ? rawText
    : "Neuromotor kinematics outperform naive scripting.";
  const seed = options.seed ?? 4201;
  const targetWpm = clamp(options.targetWpm ?? 82, 35, 135);
  const includeTypos = options.includeTypos ?? true;

  const rng = createRng(seed ^ 0x2c1b3c6d);
  const baseIkiMs = 60000 / (targetWpm * 5);

  // Determine natural typo positions (QWERTY neighbor errors)
  const typoIndices = new Set<number>();
  if (includeTypos && inputText.length >= 10) {
    const eligible: number[] = [];
    for (let i = 2; i < inputText.length - 2; i += 1) {
      const ch = inputText[i].toLowerCase();
      if (QWERTY_ADJACENCY[ch] && inputText[i - 1] !== " ") {
        eligible.push(i);
      }
    }
    for (const idx of eligible) {
      if (rng.next() < 0.042 && !typoIndices.has(idx - 1)) {
        typoIndices.add(idx);
      }
    }
    // Ensure medium/long demo phrases showcase at least one authentic typo + Backspace cycle
    if (typoIndices.size === 0 && eligible.length > 0) {
      const midSlice = eligible.slice(
        Math.floor(eligible.length * 0.3),
        Math.max(1, Math.floor(eligible.length * 0.78))
      );
      typoIndices.add(rng.choice(midSlice.length > 0 ? midSlice : eligible));
    }
  }

  const maxSteps = inputText.length + typoIndices.size * 2 + 4;
  const pink = createPinkNoiseSequence(maxSteps, seed + 77, 5);

  const events: KeystrokeEvent[] = [];
  let cursorMs = 0;
  let prevUpMs = 0;
  let prevChar = "";
  let buffer = "";
  let stepIdx = 0;

  const emitKey = (
    key: string,
    expectedChar: string,
    opts: { isTypo?: boolean; isBackspace?: boolean; extraDelayMs?: number } = {}
  ): void => {
    const isTypo = Boolean(opts.isTypo);
    const isBackspace = Boolean(opts.isBackspace);
    const hand = isBackspace ? "R" : classifyHand(key);
    const prevHand = prevChar ? classifyHand(prevChar) : null;

    let ikiMs = 0;
    if (events.length > 0) {
      const pinkFactor = Math.exp(clamp(pink[stepIdx % pink.length] * 0.16, -0.35, 0.42));
      const jitter = Math.exp(clamp(rng.gaussian() * 0.14, -0.32, 0.36));

      let digraphMult = 1.0;
      const currLow = key.toLowerCase();
      const prevLow = prevChar.toLowerCase();

      if (prevChar === " " || prevChar === "." || prevChar === ",") {
        // Brief cognitive boundary pause after space/punctuation
        digraphMult = prevChar === " " ? 1.16 : 1.42;
      } else if (prevHand && prevHand !== "Space" && hand !== "Space") {
        if (prevHand !== hand) {
          // Alternating hands overlap fluently
          digraphMult = 0.78;
        } else if (
          FINGER_GROUPS[currLow] !== undefined &&
          FINGER_GROUPS[currLow] === FINGER_GROUPS[prevLow] &&
          currLow !== prevLow
        ) {
          // Same-finger lateral jump penalty
          digraphMult = 1.38;
        } else {
          digraphMult = 1.04;
        }
      }

      if (key.length === 1 && key >= "A" && key <= "Z") {
        digraphMult *= 1.18;
      }

      ikiMs = clamp(
        baseIkiMs * pinkFactor * jitter * digraphMult + (opts.extraDelayMs ?? 0),
        48,
        540
      );
      cursorMs += ikiMs;
    }

    // Lognormal dwell around 76-94 ms; slightly tighter for fluid alternating bursts
    const dwellBase = isBackspace ? 72 : key === " " ? 86 : 82;
    const dwellMs = clamp(
      dwellBase * Math.exp(clamp(rng.gaussian() * 0.18, -0.4, 0.45)),
      42,
      165
    );

    // Compute genuine N-key rollover overlap when cursorMs precedes previous key release
    const rawOverlap = events.length > 0 ? prevUpMs - cursorMs : 0;
    // Alternating hand pairs frequently produce slight positive rollover even at moderate WPM
    let adjustedDownMs = cursorMs;
    if (
      events.length > 0 &&
      !isBackspace &&
      !events[events.length - 1].isTypo &&
      prevHand &&
      prevHand !== "Space" &&
      hand !== "Space" &&
      prevHand !== hand &&
      rawOverlap <= 0 &&
      ikiMs < baseIkiMs * 0.92 &&
      rng.next() < 0.42
    ) {
      const targetOverlap = rng.range(8, 28);
      const shiftedDown = prevUpMs - targetOverlap;
      if (shiftedDown > events[events.length - 1].downMs + 34) {
        adjustedDownMs = shiftedDown;
        ikiMs = adjustedDownMs - events[events.length - 1].downMs;
        cursorMs = adjustedDownMs;
      }
    }

    const rolloverMs =
      events.length > 0 ? Math.max(0, prevUpMs - adjustedDownMs) : 0;
    const upMs = adjustedDownMs + dwellMs;

    if (isBackspace) {
      buffer = buffer.slice(0, -1);
    } else {
      buffer += key;
    }

    events.push({
      id: events.length,
      key: isBackspace ? "Backspace" : key,
      expectedChar,
      downMs: Number(adjustedDownMs.toFixed(1)),
      upMs: Number(upMs.toFixed(1)),
      dwellMs: Number(dwellMs.toFixed(1)),
      ikiMs: Number(ikiMs.toFixed(1)),
      rolloverMs: Number(rolloverMs.toFixed(1)),
      isTypo,
      isBackspace,
      hand,
      displayTextAfter: buffer,
    });

    prevUpMs = upMs;
    prevChar = isBackspace ? "" : key;
    stepIdx += 1;
  };

  for (let i = 0; i < inputText.length; i += 1) {
    const ch = inputText[i];
    if (typoIndices.has(i)) {
      const neighbors = QWERTY_ADJACENCY[ch.toLowerCase()];
      const wrongBase = rng.choice(neighbors);
      const wrongChar =
        ch >= "A" && ch <= "Z" ? wrongBase.toUpperCase() : wrongBase;

      // Hit wrong adjacent key
      emitKey(wrongChar, ch, { isTypo: true });
      // Perceptual error detection latency (145-245 ms) before Backspace
      const recognitionPause = rng.range(135, 235);
      emitKey("Backspace", ch, {
        isBackspace: true,
        extraDelayMs: recognitionPause,
      });
      // Recovery strike on intended key
      emitKey(ch, ch, { extraDelayMs: rng.range(35, 85) });
    } else {
      emitKey(ch, ch);
    }
  }

  return {
    inputText,
    seed,
    targetWpm,
    includeTypos,
    events,
    metrics: computeKeystrokeMetrics(events, inputText),
  };
}
