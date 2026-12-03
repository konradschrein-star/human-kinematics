import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  CornerDownLeft,
  Keyboard,
  Play,
  RotateCcw,
  Shuffle,
  Square,
  Terminal,
} from "lucide-react";
import { fetchOrSimulateKeystrokes } from "../engine/api";
import { simulateHumanTyping } from "../engine/kinematics";
import type { KeystrokeEvent, KeystrokeSimulation } from "../engine/types";

interface KeystrokeLabProps {
  useLiveApi: boolean;
}

const DEFAULT_PHRASE = "Neuromotor kinematics outperform naive scripting.";

const PRESET_PHRASES: Array<{ label: string; text: string }> = [
  {
    label: "Default",
    text: DEFAULT_PHRASE,
  },
  {
    label: "Biomechanics",
    text: "Plamondon lognormal velocity profiles obey the two-thirds curvature law.",
  },
  {
    label: "Technical",
    text: "const rateHz = 500; // 1/f cadence with N-key rollover",
  },
];

const WPM_OPTIONS = [65, 85, 110] as const;

export function KeystrokeLab({ useLiveApi }: KeystrokeLabProps) {
  const [inputText, setInputText] = useState(DEFAULT_PHRASE);
  const [targetWpm, setTargetWpm] = useState<number>(85);
  const [includeTypos, setIncludeTypos] = useState(true);
  const [seed, setSeed] = useState(4201);
  const [simulation, setSimulation] = useState<KeystrokeSimulation>(() =>
    simulateHumanTyping(DEFAULT_PHRASE, {
      seed: 4201,
      targetWpm: 85,
      includeTypos: true,
    })
  );
  const [simSource, setSimSource] = useState<"browser" | "python-api">("browser");
  const [playheadMs, setPlayheadMs] = useState<number>(
    () => simulation.metrics.totalDurationMs
  );
  const [isPlaying, setIsPlaying] = useState(false);
  const [selectedEventId, setSelectedEventId] = useState<number | null>(null);

  const rafRef = useRef<number | null>(null);

  const runSimulation = async (
    nextText: string,
    nextSeed: number,
    nextWpm: number,
    nextTypos: boolean,
    autoPlay: boolean
  ): Promise<void> => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    const { simulation: nextSim, source } = await fetchOrSimulateKeystrokes(
      nextText,
      {
        seed: nextSeed,
        targetWpm: nextWpm,
        includeTypos: nextTypos,
        useLiveApi,
      }
    );
    setSimulation(nextSim);
    setSimSource(source);
    setSelectedEventId(null);

    if (autoPlay) {
      setPlayheadMs(0);
      setIsPlaying(true);
    } else {
      setPlayheadMs(nextSim.metrics.totalDurationMs);
      setIsPlaying(false);
    }
  };

  useEffect(() => {
    if (!isPlaying) return undefined;
    const total = Math.max(1, simulation.metrics.totalDurationMs);
    const startWall = performance.now() - playheadMs;

    const tick = (now: number): void => {
      const elapsed = now - startWall;
      if (elapsed >= total) {
        setPlayheadMs(total);
        setIsPlaying(false);
        rafRef.current = null;
      } else {
        setPlayheadMs(elapsed);
        rafRef.current = window.requestAnimationFrame(tick);
      }
    };

    rafRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [isPlaying, simulation]);

  const { events, metrics } = simulation;

  // Determine live visible buffer & currently depressed keys at playheadMs
  const playbackState = useMemo(() => {
    let lastEvent: KeystrokeEvent | null = null;
    const activeKeys: KeystrokeEvent[] = [];

    for (let i = 0; i < events.length; i += 1) {
      const ev = events[i];
      if (ev.downMs <= playheadMs) {
        lastEvent = ev;
        if (ev.upMs >= playheadMs) {
          activeKeys.push(ev);
        }
      } else {
        break;
      }
    }

    const displayedText = lastEvent ? lastEvent.displayTextAfter : "";
    const lastIsTypo = Boolean(lastEvent?.isTypo);
    return { displayedText, lastEvent, activeKeys, lastIsTypo };
  }, [events, playheadMs]);

  const inspectedEvent: KeystrokeEvent | null = useMemo(() => {
    if (selectedEventId !== null) {
      return events.find((e) => e.id === selectedEventId) ?? null;
    }
    return playbackState.lastEvent ?? events[0] ?? null;
  }, [events, playbackState.lastEvent, selectedEventId]);

  // Gantt chart scaling: 0.14 px per ms (clamped so total width is comfortable & scrollable)
  const totalMs = Math.max(600, metrics.totalDurationMs + 140);
  const pxPerMs = 0.16;
  const ganttPadL = 44;
  const ganttWidth = Math.max(760, Math.round(totalMs * pxPerMs + ganttPadL + 36));
  const laneCount = 5;
  const laneHeight = 28;
  const ganttTop = 26;
  const ganttHeight = ganttTop + laneCount * laneHeight + 24;

  // IKI Sparkline SVG geometry
  const sparkW = 460;
  const sparkH = 128;
  const sparkPadL = 34;
  const sparkPadR = 12;
  const sparkPadT = 14;
  const sparkPadB = 22;
  const sparkPlotW = sparkW - sparkPadL - sparkPadR;
  const sparkPlotH = sparkH - sparkPadT - sparkPadB;

  const ikiSeries = useMemo(() => events.slice(1).map((e) => e.ikiMs), [events]);
  const maxIki = Math.max(260, Math.ceil(Math.max(...ikiSeries, 200) / 50) * 50);

  const ikiPath = useMemo(() => {
    if (ikiSeries.length < 2) return "";
    return ikiSeries
      .map((val, idx) => {
        const x =
          sparkPadL + (idx / Math.max(1, ikiSeries.length - 1)) * sparkPlotW;
        const y =
          sparkPadT + sparkPlotH - (Math.min(val, maxIki) / maxIki) * sparkPlotH;
        return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }, [ikiSeries, maxIki, sparkPlotH, sparkPlotW]);

  const meanIkiY =
    sparkPadT +
    sparkPlotH -
    (Math.min(metrics.ikiMeanMs, maxIki) / maxIki) * sparkPlotH;

  return (
    <div className="flex flex-col gap-4">
      {/* Top Input & Controls Strip */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3.5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
          <div className="flex-1">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <label
                htmlFor="keystroke-phrase-input"
                className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200"
              >
                <Keyboard className="size-3.5 text-indigo-400" strokeWidth={1.75} />
                <span>Target Phrase</span>
              </label>

              <div className="flex items-center gap-1">
                {PRESET_PHRASES.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setInputText(preset.text);
                      void runSimulation(
                        preset.text,
                        seed + 1,
                        targetWpm,
                        includeTypos,
                        true
                      );
                      setSeed((s) => s + 1);
                    }}
                    className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] font-medium text-zinc-400 transition-colors hover:border-zinc-700 hover:text-zinc-200"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <input
              id="keystroke-phrase-input"
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              maxLength={140}
              placeholder="Enter text to synthesize 1/f neuromotor typing..."
              className="w-full rounded-md border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-indigo-500/60 focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Target WPM Selector */}
            <div className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5">
              {WPM_OPTIONS.map((wpm) => (
                <button
                  key={wpm}
                  type="button"
                  onClick={() => {
                    setTargetWpm(wpm);
                    void runSimulation(
                      inputText,
                      seed,
                      wpm,
                      includeTypos,
                      false
                    );
                  }}
                  className={`rounded px-2 py-1 font-mono text-[11px] tabular-nums transition-colors ${
                    targetWpm === wpm
                      ? "bg-zinc-800 text-zinc-100"
                      : "text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  {wpm} WPM
                </button>
              ))}
            </div>

            {/* Typos Toggle */}
            <button
              type="button"
              aria-pressed={includeTypos}
              onClick={() => {
                const next = !includeTypos;
                setIncludeTypos(next);
                void runSimulation(inputText, seed, targetWpm, next, false);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors active:scale-[0.97] ${
                includeTypos
                  ? "border-amber-500/35 bg-amber-500/10 text-amber-300/90"
                  : "border-zinc-800 bg-zinc-950 text-zinc-500 hover:text-zinc-300"
              }`}
            >
              <CornerDownLeft className="size-3.5" strokeWidth={1.75} />
              <span>QWERTY Typos</span>
            </button>

            {/* Reseed */}
            <button
              type="button"
              onClick={() => {
                const nextSeed = seed + 37;
                setSeed(nextSeed);
                void runSimulation(
                  inputText,
                  nextSeed,
                  targetWpm,
                  includeTypos,
                  true
                );
              }}
              title="Generate fresh stochastic trial"
              className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs font-medium text-zinc-300 transition-colors hover:border-zinc-700 hover:text-zinc-100 active:scale-[0.97]"
            >
              <Shuffle className="size-3.5" strokeWidth={1.75} />
              <span>Seed</span>
            </button>

            {/* Primary Simulate Button */}
            <button
              type="button"
              onClick={() => {
                if (isPlaying) {
                  setIsPlaying(false);
                } else {
                  const nextSeed = seed + 1;
                  setSeed(nextSeed);
                  void runSimulation(
                    inputText,
                    nextSeed,
                    targetWpm,
                    includeTypos,
                    true
                  );
                }
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/60 bg-indigo-500 px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-indigo-400 active:scale-[0.96]"
            >
              {isPlaying ? (
                <>
                  <Square className="size-3.5 fill-current" strokeWidth={1.75} />
                  <span>Pause Playback</span>
                </>
              ) : (
                <>
                  <Play className="size-3.5 fill-current" strokeWidth={1.75} />
                  <span>Simulate Human Typing</span>
                </>
              )}
            </button>
          </div>
        </div>
      </section>

      {/* Live Animated Typing Terminal Preview */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2">
          <div className="flex items-center gap-2">
            <Terminal className="size-3.5 text-indigo-400" strokeWidth={1.75} />
            <h2 className="text-xs font-semibold text-zinc-100">
              Live Typo & Self-Correction Playback
            </h2>
            <span className="rounded border border-zinc-800 bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
              {simSource === "python-api" ? "Python Engine" : "1/f Pink-Noise Engine"}
            </span>
          </div>

          <div className="flex items-center gap-3 font-mono text-[11px] text-zinc-400 tabular-nums">
            <span>
              Active:{" "}
              <strong className="text-zinc-100">
                {playbackState.activeKeys.length > 0
                  ? playbackState.activeKeys
                      .map((k) => (k.key === " " ? "Space" : k.key))
                      .join(" + ")
                  : "idle"}
              </strong>
            </span>
            <span className="text-zinc-700">|</span>
            <span>
              {Math.round(playheadMs)} / {Math.round(metrics.totalDurationMs)} ms
            </span>
            <button
              type="button"
              onClick={() => {
                setPlayheadMs(0);
                setIsPlaying(true);
              }}
              className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-300 hover:border-zinc-700 hover:text-zinc-100"
            >
              <RotateCcw className="size-3" strokeWidth={1.75} />
              Replay
            </button>
          </div>
        </div>

        <div className="p-3.5">
          <div className="min-h-[64px] rounded-md border border-zinc-800 bg-zinc-950 px-4 py-3 font-mono text-sm leading-relaxed text-zinc-100">
            {playbackState.lastIsTypo && playbackState.displayedText.length > 0 ? (
              <>
                <span>{playbackState.displayedText.slice(0, -1)}</span>
                <span className="rounded bg-amber-500/20 px-0.5 text-amber-300 underline decoration-amber-400/70">
                  {playbackState.displayedText.slice(-1)}
                </span>
              </>
            ) : (
              <span>{playbackState.displayedText}</span>
            )}
            <span
              className={`ml-0.5 inline-block h-4 w-2 align-middle ${
                isPlaying ? "bg-indigo-400" : "bg-zinc-600"
              }`}
            />
            {playbackState.displayedText.length === 0 && !isPlaying && (
              <span className="text-zinc-600">
                Click Simulate Human Typing to animate keystrokes...
              </span>
            )}
          </div>
        </div>
      </section>

      {/* Keystroke Timeline & Rollover Gantt Strip */}
      <section className="rounded-lg border border-zinc-800 bg-zinc-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-3.5 py-2">
          <div className="flex items-center gap-2">
            <Activity className="size-3.5 text-indigo-400" strokeWidth={1.75} />
            <h2 className="text-xs font-semibold text-zinc-100">
              Keystroke Dwell & N-Key Rollover Gantt Strip
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[11px] text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-indigo-500/80" />
              <span>Standard Dwell</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-indigo-300" />
              <span>Rollover Overlap</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-amber-500/80" />
              <span>Typo / Backspace</span>
            </span>

            {inspectedEvent && (
              <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-300 tabular-nums">
                [{inspectedEvent.key === " " ? "Space" : inspectedEvent.key}]
                {" "}dwell {inspectedEvent.dwellMs.toFixed(0)}ms · IKI{" "}
                {inspectedEvent.ikiMs.toFixed(0)}ms
                {inspectedEvent.rolloverMs > 0
                  ? ` · rollover +${inspectedEvent.rolloverMs.toFixed(0)}ms`
                  : ""}
              </span>
            )}
          </div>
        </div>

        <div className="overflow-x-auto bg-zinc-950 p-2">
          <svg
            width={ganttWidth}
            height={ganttHeight}
            className="block"
            role="img"
            aria-label="Keystroke dwell and rollover overlap Gantt chart"
          >
            {/* Millisecond gridlines every 500 ms */}
            {Array.from(
              { length: Math.ceil(totalMs / 500) + 1 },
              (_, i) => i * 500
            ).map((ms) => {
              const x = ganttPadL + ms * pxPerMs;
              return (
                <g key={ms}>
                  <line
                    x1={x}
                    y1={ganttTop - 6}
                    x2={x}
                    y2={ganttHeight - 18}
                    stroke="#1c1c21"
                    strokeWidth="1"
                  />
                  <text
                    x={x}
                    y={ganttHeight - 5}
                    textAnchor="middle"
                    className="fill-zinc-500 font-mono text-[9.5px] tabular-nums"
                  >
                    {ms}ms
                  </text>
                </g>
              );
            })}

            {/* Cycling Lane Guides */}
            {Array.from({ length: laneCount }, (_, lane) => {
              const y = ganttTop + lane * laneHeight;
              return (
                <g key={lane}>
                  <line
                    x1={ganttPadL}
                    y1={y + laneHeight / 2}
                    x2={ganttWidth - 16}
                    y2={y + laneHeight / 2}
                    stroke="#141418"
                    strokeWidth="1"
                  />
                  <text
                    x={ganttPadL - 8}
                    y={y + laneHeight / 2 + 3}
                    textAnchor="end"
                    className="fill-zinc-600 font-mono text-[9px] tabular-nums"
                  >
                    CH{lane + 1}
                  </text>
                </g>
              );
            })}

            {/* Rollover Overlap Vertical Highlight Connectors */}
            {events.map((ev, idx) => {
              if (idx === 0 || ev.rolloverMs <= 0) return null;
              const prev = events[idx - 1];
              const x0 = ganttPadL + ev.downMs * pxPerMs;
              const w = Math.max(2, ev.rolloverMs * pxPerMs);
              const prevLane = (idx - 1) % laneCount;
              const currLane = idx % laneCount;
              const yTop = ganttTop + Math.min(prevLane, currLane) * laneHeight + 6;
              const yBot = ganttTop + Math.max(prevLane, currLane) * laneHeight + 22;
              return (
                <g key={`ro-${ev.id}`}>
                  <rect
                    x={x0}
                    y={yTop}
                    width={w}
                    height={yBot - yTop}
                    fill="rgba(165, 180, 252, 0.22)"
                    stroke="rgba(165, 180, 252, 0.55)"
                    strokeWidth="0.75"
                  />
                  {prev.upMs > ev.downMs && (
                    <title>
                      Rollover overlap: {ev.rolloverMs.toFixed(1)} ms between{" "}
                      {prev.key} and {ev.key}
                    </title>
                  )}
                </g>
              );
            })}

            {/* Keystroke Dwell Bars */}
            {events.map((ev, idx) => {
              const lane = idx % laneCount;
              const x = ganttPadL + ev.downMs * pxPerMs;
              const width = Math.max(6, ev.dwellMs * pxPerMs);
              const y = ganttTop + lane * laneHeight + 5;
              const isSelected = inspectedEvent?.id === ev.id;
              const isFuture = ev.downMs > playheadMs;

              const fill =
                ev.isTypo || ev.isBackspace
                  ? "rgba(245, 158, 11, 0.78)"
                  : ev.key === " "
                    ? "#52525b"
                    : "#6366f1";

              const label =
                ev.isBackspace ? "BS" : ev.key === " " ? "SP" : ev.key;

              return (
                <g
                  key={ev.id}
                  onClick={() => setSelectedEventId(ev.id)}
                  onMouseEnter={() => setSelectedEventId(ev.id)}
                  className="cursor-pointer"
                  opacity={isFuture ? 0.3 : 1}
                >
                  <rect
                    x={x}
                    y={y}
                    width={width}
                    height={18}
                    rx={3}
                    fill={fill}
                    stroke={isSelected ? "#f4f4f5" : "#09090b"}
                    strokeWidth={isSelected ? 1.25 : 0.75}
                  />
                  <text
                    x={x + width / 2}
                    y={y + 12.5}
                    textAnchor="middle"
                    className="pointer-events-none fill-zinc-950 font-mono text-[9.5px] font-semibold"
                  >
                    {label}
                  </text>
                </g>
              );
            })}

            {/* Live Playhead Vertical Line */}
            <line
              x1={ganttPadL + playheadMs * pxPerMs}
              y1={ganttTop - 8}
              x2={ganttPadL + playheadMs * pxPerMs}
              y2={ganttHeight - 16}
              stroke="#e4e4e7"
              strokeWidth="1.25"
              strokeOpacity="0.7"
            />
          </svg>
        </div>
      </section>

      {/* Bottom Telemetry Grid + 1/f IKI Rhythm Waveform */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* 6 Tabular Keystroke Metrics */}
        <section className="grid grid-cols-2 gap-2.5 rounded-lg border border-zinc-800 bg-zinc-900 p-3 sm:grid-cols-3 lg:col-span-7">
          <KeyMetricCard
            label="Effective WPM"
            value={metrics.wpm.toFixed(1)}
            sub={`target ${simulation.targetWpm} WPM`}
          />
          <KeyMetricCard
            label="IKI Mean"
            value={`${metrics.ikiMeanMs.toFixed(0)} ms`}
            sub={`SD ${metrics.ikiSdMs.toFixed(0)} ms`}
          />
          <KeyMetricCard
            label="IKI CV"
            value={metrics.ikiCv.toFixed(3)}
            sub="human [0.22–0.55]"
          />
          <KeyMetricCard
            label="Dwell Mean"
            value={`${metrics.dwellMeanMs.toFixed(0)} ms`}
            sub={`${metrics.keystrokeCount} total events`}
          />
          <KeyMetricCard
            label="Rollover %"
            value={`${metrics.rolloverPct.toFixed(1)}%`}
            sub="N-key overlap rate"
            accent
          />
          <KeyMetricCard
            label="Typo Rate"
            value={`${metrics.typoRatePct.toFixed(1)}%`}
            sub={`${metrics.typoCount} self-corrected`}
          />
        </section>

        {/* 1/f Pink-Noise IKI Cadence Waveform */}
        <section className="rounded-lg border border-zinc-800 bg-zinc-900 p-3 lg:col-span-5">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-zinc-100">
              1/f Inter-Key Interval Rhythm
            </h3>
            <div className="flex items-center gap-3 font-mono text-[10px] text-zinc-400 tabular-nums">
              <span className="inline-flex items-center gap-1 text-zinc-500">
                <span className="inline-block w-3 border-t border-dashed border-zinc-500" />
                metronome
              </span>
              <span>lag-1 r = {metrics.pinkNoiseLag1Corr.toFixed(2)}</span>
            </div>
          </div>

          <div className="rounded-md border border-zinc-800/80 bg-zinc-950 p-1">
            <svg
              viewBox={`0 0 ${sparkW} ${sparkH}`}
              className="block h-auto w-full"
              role="img"
              aria-label="Inter-key interval rhythm compared to synthetic flat baseline"
            >
              {[0, 0.5, 1].map((f) => {
                const y = sparkPadT + sparkPlotH * (1 - f);
                return (
                  <g key={f}>
                    <line
                      x1={sparkPadL}
                      y1={y}
                      x2={sparkW - sparkPadR}
                      y2={y}
                      stroke="#1c1c21"
                      strokeWidth="1"
                    />
                    <text
                      x={sparkPadL - 5}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-zinc-500 font-mono text-[8.5px] tabular-nums"
                    >
                      {Math.round(maxIki * f)}
                    </text>
                  </g>
                );
              })}

              {/* Synthetic constant robot IKI baseline */}
              <line
                x1={sparkPadL}
                y1={meanIkiY}
                x2={sparkW - sparkPadR}
                y2={meanIkiY}
                stroke="#52525b"
                strokeDasharray="4 4"
                strokeWidth="1"
              />

              {/* Human 1/f IKI trace */}
              <path
                d={ikiPath}
                fill="none"
                stroke="#818cf8"
                strokeWidth="1.6"
                strokeLinejoin="round"
              />

              <text
                x={sparkPadL}
                y={sparkH - 5}
                className="fill-zinc-500 font-mono text-[8.5px]"
              >
                keystroke index →
              </text>
            </svg>
          </div>
        </section>
      </div>
    </div>
  );
}

interface KeyMetricCardProps {
  label: string;
  value: string;
  sub: string;
  accent?: boolean;
}

function KeyMetricCard({ label, value, sub, accent }: KeyMetricCardProps) {
  return (
    <div className="rounded-md border border-zinc-800/90 bg-zinc-950 px-3 py-2.5">
      <div className="text-[10px] font-medium tracking-wide text-zinc-500 uppercase">
        {label}
      </div>
      <div
        className={`mt-1 font-mono text-base font-semibold tabular-nums ${
          accent ? "text-indigo-300" : "text-zinc-100"
        }`}
      >
        {value}
      </div>
      <div className="mt-0.5 font-mono text-[10px] text-zinc-500 tabular-nums">
        {sub}
      </div>
    </div>
  );
}
