"""Motor-environment simulator: EPP ballistics, DPI, USB polling, and coalescing.

Forward-simulates the hardware and browser event pipeline that transforms an
ideal continuous ``(x, y, t)`` kinematic path into a quantized pointer event
stream:

  1. **Sensor DPI** — converts pixel displacements into discrete sensor counts
     ("mickeys") scaled by ``dpi / 96``.
  2. **Enhanced-Pointer-Precision (EPP) ballistics** — piecewise-linear velocity
     gain curve anchored to the classic Windows ``SmoothMouseXCurve`` /
     ``SmoothMouseYCurve`` specification (Microsoft "Pointer Ballistics"
     whitepaper), normalized so low-speed motion has unity gain while ballistic
     motion accelerates smoothly.
  3. **Integer pixel quantization** — whole-pixel coordinates with a carried
     sub-pixel remainder accumulator.
  4. **USB polling-rate sampling** — 125 / 500 / 1,000 Hz device reports with
     1/f-modulated interval jitter (never pinned to a round-millisecond grid).
  5. **Browser frame coalescing** — models ``pointermove`` coalescing at
     60–125 Hz display refresh cadences alongside raw high-rate device bursts
     (``getCoalescedEvents()``).

Pure and deterministic given ``(params, seed)``; ``numpy`` only.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .latent import latent_multiplier
from .persona import PersonaParams
from .sigma_lognormal import InputDevice

__all__ = [
    "Stream",
    "EPP_XCURVE",
    "EPP_YCURVE",
    "SCREEN_DPI_REF",
    "POLL_RATES",
    "DEFAULT_POLL_HZ",
    "OBSERVE_HZ_BAND",
    "INJECT_MIN_DT",
    "EPP_CURVE",
    "apply_epp",
    "poll_hz_for_persona",
    "observe_hz_for_seed",
    "coalesce_stream",
    "to_device_stream",
    "injectable_stream",
    "dt_series",
    "quantization_ok",
    "is_on_round_ms_grid",
    "poll_interval_hz",
]

Stream = list[tuple[int, int, float]]

# --------------------------------------------------------------------------- #
# EPP acceleration curve (default SmoothMouse X/Y control points)
# --------------------------------------------------------------------------- #
# Input velocity nodes (mickeys per millisecond).
EPP_XCURVE: tuple[float, ...] = (0.0, 0.43001, 1.25, 3.86, 40.0)
# Output velocity nodes (screen pixels per millisecond).
EPP_YCURVE: tuple[float, ...] = (0.0, 1.36981, 5.29981, 24.29975, 568.0)

# First-segment gain (Y1/X1); used to normalize the slowest segment to unity.
_BASE_GAIN: float = EPP_YCURVE[1] / EPP_XCURVE[1]  # 3.18553...

_X = np.asarray(EPP_XCURVE, dtype=float)
_Y = np.asarray(EPP_YCURVE, dtype=float)

# Reference screen DPI (96 DPI = 100% desktop scale).
SCREEN_DPI_REF: float = 96.0

# Modeled USB polling rates (Hz) and default when unspecified.
POLL_RATES: tuple[float, ...] = (125.0, 500.0, 1000.0)
DEFAULT_POLL_HZ: float = 125.0

# --------------------------------------------------------------------------- #
# Observed browser frame-coalesced reporting cadence (60-125 Hz display range).
# --------------------------------------------------------------------------- #
OBSERVE_HZ_BAND: tuple[float, float] = (58.0, 125.0)
_OBS_JITTER_SD: float = 0.10
_OBS_PIXEL_JITTER_SD: float = 0.5

# Device-dt coloring: shared 1/f drift plus small white USB jitter.
_POLL_JITTER_SD: float = 0.06
_DEVICE_DT_LATENT_GAIN: float = 0.55


def EPP_CURVE(velocity: float) -> float:
    """Normalized Enhanced-Pointer-Precision gain for an input ``velocity`` (mickeys/ms).

    Returns the ballistic gain normalized so the slowest segment is ``1.0``,
    rising monotonically through the modeled range and saturating at the top
    node.
    """
    v = float(velocity)
    if v <= EPP_XCURVE[1]:
        return 1.0
    if v >= EPP_XCURVE[-1]:
        v = EPP_XCURVE[-1]
    out_v = float(np.interp(v, _X, _Y))
    return (out_v / v) / _BASE_GAIN


def apply_epp(counts: float, dt: float, *, pointer_speed: float) -> float:
    """Apply forward EPP ballistics to ``counts`` moved over ``dt`` seconds."""
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    velocity = abs(counts) / (dt * 1000.0)
    return counts * EPP_CURVE(velocity) * pointer_speed


# --------------------------------------------------------------------------- #
# Device-stream transform
# --------------------------------------------------------------------------- #
def poll_hz_for_persona(params: PersonaParams) -> float:
    """Stable USB polling rate (125 / 500 / 1000 Hz) derived from subject device traits."""
    key = f"{params.dpi:.6f}\x1f{params.pointer_speed:.6f}".encode()
    idx = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(POLL_RATES)
    return POLL_RATES[idx]


def observe_hz_for_seed(seed: int) -> float:
    """Observed browser ``pointermove`` cadence drawn per action from ``seed``."""
    key = f"obs\x1f{int(seed)}".encode()
    u = (int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 1_000_000) / 1_000_000.0
    lo, hi = OBSERVE_HZ_BAND
    return lo + u * (hi - lo)


def coalesce_stream(stream: Stream, hz: float, rng: np.random.Generator) -> Stream:
    """Coalesce a high-rate device stream onto a jittered display-frame cadence ``hz``."""
    arr = np.asarray(stream, dtype=float)
    if len(arr) < 3:
        return stream
    t = arr[:, 2]
    t0, t1 = float(t[0]), float(t[-1])
    dur = t1 - t0
    if dur <= 0:
        return stream
    n = max(3, int(round(dur * hz)) + 1)
    frames = np.linspace(t0, t1, n)
    if n > 2:
        step = dur / (n - 1)
        jit = _OBS_JITTER_SD * step * rng.standard_normal(n)
        jit[0] = jit[-1] = 0.0
        frames = np.clip(frames + jit, t0, t1)
        frames = np.maximum.accumulate(frames)
    xf = np.interp(frames, t, arr[:, 0])
    yf = np.interp(frames, t, arr[:, 1])
    jit_x = _OBS_PIXEL_JITTER_SD * rng.standard_normal(n)
    jit_y = _OBS_PIXEL_JITTER_SD * rng.standard_normal(n)
    if n > 0:
        jit_x[0] = jit_x[-1] = 0.0
        jit_y[0] = jit_y[-1] = 0.0
    xf = xf + jit_x
    yf = yf + jit_y
    x = np.round(xf)
    y = np.round(yf)
    return [(int(x[i]), int(y[i]), float(frames[i])) for i in range(n)]


def _poll_times(
    t0: float,
    t1: float,
    interval: float,
    rng: np.random.Generator,
    *,
    latent_mult: np.ndarray | None = None,
) -> np.ndarray:
    """Non-uniform, off-round-ms USB polling timestamps spanning ``[t0, t1]``."""
    dur = max(t1 - t0, interval)
    n = max(2, int(round(dur / interval)) + 1)
    jitter = np.clip(1.0 + _POLL_JITTER_SD * rng.standard_normal(n - 1), 0.55, 1.45)
    intervals = interval * jitter
    if latent_mult is not None:
        m = np.asarray(latent_mult, dtype=float)
        if m.size >= n - 1:
            intervals = intervals * m[: n - 1]
    times = np.concatenate([[t0], t0 + np.cumsum(intervals)])
    return times


def to_device_stream(
    path: list[tuple[float, float, float]],
    *,
    params: PersonaParams,
    seed: int,
    poll_hz: float | None = None,
    observe: bool = True,
    observe_hz: float | None = None,
    device: InputDevice | str | None = None,
) -> Stream:
    """Transform an ideal ``(x, y, t)`` path into a quantized device/browser stream.

    Pipeline (deterministic given ``params`` + ``seed``):
      1. Jittered USB polling grid (``poll_hz``; derived from ``params`` if ``None``).
      2. DPI sensor-count quantization (``dpi / 96`` counts/px).
      3. Inverse + forward EPP ballistic gain shaping.
      4. Whole-pixel quantization with carried sub-pixel accumulator.
      5. Optional display-frame coalescing (``observe=True`` models ``pointermove``;
         ``observe=False`` returns the full 125–1,000 Hz ``getCoalescedEvents()``
         hardware stream).
    """
    if len(path) < 2:
        raise ValueError("path must contain at least two samples")

    rng = np.random.default_rng(seed)

    dev_str = (
        device.value
        if isinstance(device, InputDevice)
        else (str(device).lower() if device is not None else None)
    )
    if dev_str == "touch":
        raw_stream: Stream = []
        for sx, sy, st in path:
            def_x = float(rng.normal(0.0, 0.45))
            def_y = float(rng.normal(0.0, 0.45))
            raw_stream.append((int(round(sx + def_x)), int(round(sy + def_y)), float(st)))
        if observe:
            obs_hz = float(observe_hz) if observe_hz is not None else observe_hz_for_seed(seed)
            obs_rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(0x0B5E_0B5E_0B5E))
            return coalesce_stream(raw_stream, obs_hz, obs_rng)
        return raw_stream

    hz = float(poll_hz) if poll_hz is not None else poll_hz_for_persona(params)
    interval = 1.0 / hz

    arr = np.asarray(path, dtype=float)
    xs, ys, ts = arr[:, 0], arr[:, 1], arr[:, 2]
    t0, t1 = float(ts[0]), float(ts[-1])

    dur = max(t1 - t0, interval)
    n_poll = max(2, int(round(dur / interval)) + 1)
    latent_mult = np.asarray(
        latent_multiplier(
            n_poll,
            alpha_target=params.alpha_target,
            seed=seed,
            gain=_DEVICE_DT_LATENT_GAIN,
        ),
        dtype=float,
    )
    times = _poll_times(t0, t1, interval, rng, latent_mult=latent_mult)
    px_at = np.interp(times, ts, xs)
    py_at = np.interp(times, ts, ys)

    count_scale = params.dpi / SCREEN_DPI_REF
    pointer_speed = params.pointer_speed

    pos = np.array([round(px_at[0]), round(py_at[0])], dtype=float)
    resid = np.zeros(2)
    stream: Stream = [(int(pos[0]), int(pos[1]), float(times[0]))]

    for k in range(1, len(times)):
        disp = np.array([px_at[k] - px_at[k - 1], py_at[k] - py_at[k - 1]])
        dt = times[k] - times[k - 1]
        dt_ms = dt * 1000.0
        v_counts = (float(np.hypot(*disp)) * count_scale) / max(dt_ms, 1e-9)
        gain = EPP_CURVE(v_counts) * pointer_speed
        gain = gain if gain > 1e-9 else 1e-9
        counts = np.round(disp * count_scale / gain)
        px = counts / count_scale * gain
        resid += px
        step = np.round(resid)
        resid -= step
        pos += step
        stream.append((int(pos[0]), int(pos[1]), float(times[k])))

    if observe:
        obs_hz = float(observe_hz) if observe_hz is not None else observe_hz_for_seed(seed)
        obs_rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(0x0B5E_0B5E_0B5E))
        return coalesce_stream(stream, obs_hz, obs_rng)

    return stream


# --------------------------------------------------------------------------- #
# Stream decimation and inspection helpers
# --------------------------------------------------------------------------- #

#: Minimum inter-sample interval (seconds) for coarse-timer stream decimation
#: (~250-330 Hz, denser than typical 60-120 Hz browser frame coalescing).
INJECT_MIN_DT: float = 0.003


def injectable_stream(stream: Stream, *, min_dt: float = INJECT_MIN_DT) -> Stream:
    """Decimate ``stream`` to a subsequence spaced by at least ``min_dt`` seconds.

    Preserves the first and last samples and all retained original timestamps so
    path geometry, velocity profile, and total duration remain intact.
    """
    if len(stream) < 3:
        return list(stream)
    dt_min = max(0.0, float(min_dt))
    out: Stream = [stream[0]]
    last_t = stream[0][2]
    for sample in stream[1:-1]:
        if sample[2] - last_t >= dt_min:
            out.append(sample)
            last_t = sample[2]
    out.append(stream[-1])
    return out


def dt_series(stream: Stream) -> list[float]:
    """Consecutive inter-sample intervals Δt (seconds)."""
    return [stream[i + 1][2] - stream[i][2] for i in range(len(stream) - 1)]


def quantization_ok(stream: Stream) -> bool:
    """True iff every coordinate is an integer (whole-pixel quantization)."""
    for x, y, _t in stream:
        if float(x) != int(x) or float(y) != int(y):
            return False
    return True


def is_on_round_ms_grid(stream: Stream, *, tol_ms: float = 0.05) -> bool:
    """True iff the Δt series is pinned to a round-millisecond grid."""
    dts = dt_series(stream)
    if not dts:
        return False
    dts_ms = np.asarray(dts) * 1000.0
    resid = np.abs(dts_ms - np.round(dts_ms))
    on_grid = resid < tol_ms
    return bool(np.mean(on_grid) >= 0.9)


def poll_interval_hz(stream: Stream) -> float:
    """Estimate the effective reporting rate (Hz) as ``1 / mean(Δt)``."""
    dts = dt_series(stream)
    if not dts:
        return 0.0
    mean_dt = float(np.mean(dts))
    return 1.0 / mean_dt if mean_dt > 0 else 0.0
