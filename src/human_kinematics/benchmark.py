"""Reproducible kinematic benchmark harness comparing Linear, WindMouse, and Sigma-Lognormal v4.

Provides:
  * :func:`simulate_single_reach` — simulates one aimed reach for ``linear_robot``,
    ``windmouse``, or ``sigma_lognormal_v4``, returning sampled ``(x, y, t, v)``
    points (25 ms sliding-window velocity), browser-coalesced ``(x, y, t)``
    events, and per-reach kinematic/spectral metrics.
  * :func:`simulate_typing` — simulates 1/f keystroke dynamics (dwell, IKI,
    rollover, adjacency/swap/delayed typo bursts) with structured JSON metrics.
  * :func:`benchmark_models` — evaluates all three models across ``n_reaches``
    Fitts-varied targets and ``n_personas`` subjects across 125 / 500 / 1,000 Hz
    USB polling rates, returning clean, reproducible JSON metrics and an
    auditable composite human-likeness score.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from .keystroke import committed_text, dwell_series, iki_series, rollover_rate, type_plan
from .motor_env import POLL_RATES, to_device_stream
from .noise import dfa_alpha
from .persona import apply_speed
from .sigma_lognormal import InputDevice, generate_path, has_corrective_submovement
from .validate import _persona_motor
from .version_spec import cohort_min_distance, resolve_persona
from .windmouse import wind_mouse_path

__all__ = [
    "MODELS",
    "DEFAULT_BENCHMARK_TEXT",
    "sliding_window_velocity",
    "tremor_spectral_ratio",
    "reach_metrics",
    "simulate_single_reach",
    "simulate_typing",
    "benchmark_models",
]

MODELS: tuple[str, ...] = ("linear_robot", "windmouse", "sigma_lognormal_v4")

DEFAULT_BENCHMARK_TEXT = (
    "The quick brown fox jumps over the lazy dog while a quiet researcher "
    "measures natural pointer acceleration, ballistic asymmetry, and keystroke cadence."
)

_VEL_WINDOW_S = 0.025  # 25 ms sliding-window tangential velocity
_T_PEAK_BAND = (0.28, 0.50)


# --------------------------------------------------------------------------- #
# Low-level trajectory metrics
# --------------------------------------------------------------------------- #
def sliding_window_velocity(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    *,
    window_s: float = _VEL_WINDOW_S,
) -> np.ndarray:
    """Tangential speed (px/s) over a symmetric sliding time window ``window_s``."""
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=float)
    if n == 1:
        return np.zeros(1, dtype=float)

    dx = np.diff(xs)
    dy = np.diff(ys)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])
    half_w = 0.5 * max(1e-4, float(window_s))

    lo_idx = np.searchsorted(ts, ts - half_w, side="left")
    hi_idx = np.searchsorted(ts, ts + half_w, side="right") - 1
    lo_idx = np.clip(lo_idx, 0, n - 1)
    hi_idx = np.clip(hi_idx, 0, n - 1)

    vel = np.zeros(n, dtype=float)
    for i in range(n):
        lo = int(lo_idx[i])
        hi = int(hi_idx[i])
        if hi <= lo:
            lo = max(0, i - 1)
            hi = min(n - 1, i + 1)
        dt = float(ts[hi] - ts[lo])
        vel[i] = float(arc[hi] - arc[lo]) / dt if dt > 1e-9 else 0.0
    return vel


def _movavg(a: np.ndarray, w: int) -> np.ndarray:
    if w < 2:
        return a.astype(float)
    pad = w // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    kern = np.ones(w, dtype=float) / w
    return np.convolve(ap, kern, mode="same")[pad : pad + len(a)]


def tremor_spectral_ratio(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    *,
    tremor_band: tuple[float, float] = (8.0, 12.0),
    noise_band: tuple[float, float] = (20.0, 50.0),
    fs: float = 200.0,
) -> float:
    """Mean PSD ratio of physiological tremor band (8-12 Hz) over high-frequency
    noise floor (20-50 Hz) on the high-passed tangential velocity residual.

    Computing the spectrum on the first derivative (velocity) whitens ``1/f^2``
    positional random walks while preserving narrowband 8-12 Hz physiological
    tremor oscillations.
    """
    if len(ts) < 8:
        return 0.0
    dur = float(ts[-1] - ts[0])
    if dur <= 0.05:
        return 0.0

    # Deduplicate non-increasing timestamps before uniform resampling.
    keep = np.concatenate([[True], np.diff(ts) > 1e-9])
    t_u = ts[keep]
    x_u = xs[keep]
    y_u = ys[keep]
    if len(t_u) < 6:
        return 0.0

    n = max(64, int(round(dur * fs)) + 1)
    grid = np.linspace(float(t_u[0]), float(t_u[-1]), n)
    rx = np.interp(grid, t_u, x_u)
    ry = np.interp(grid, t_u, y_u)

    # First derivative whitens 1/f^2 random walks; subtract ~5 Hz ballistic envelope.
    vx = np.gradient(rx, 1.0 / fs)
    vy = np.gradient(ry, 1.0 / fs)
    w = max(3, int(round(fs / 5.0)))
    resid_x = vx - _movavg(vx, w)
    resid_y = vy - _movavg(vy, w)

    if float(np.std(resid_x) + np.std(resid_y)) < 1e-6:
        return 0.0

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(resid_x)) ** 2 + np.abs(np.fft.rfft(resid_y)) ** 2

    t_mask = (freqs >= tremor_band[0]) & (freqs <= tremor_band[1])
    n_mask = (freqs >= noise_band[0]) & (freqs <= noise_band[1])
    if not np.any(t_mask) or not np.any(n_mask):
        return 0.0

    tremor_density = float(np.mean(psd[t_mask]))
    noise_density = float(np.mean(psd[n_mask]))
    if noise_density <= 1e-12:
        return 0.0
    return float(tremor_density / noise_density)


def reach_metrics(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    *,
    target_width: float = 40.0,
) -> dict[str, float | bool | int]:
    """Compute core kinematic & spectral metrics for one trajectory."""
    n = len(ts)
    if n < 2:
        return {
            "n_points": int(n),
            "duration_s": 0.0,
            "chord_px": 0.0,
            "path_length_px": 0.0,
            "path_ratio": 1.0,
            "is_straight": True,
            "t_peak": 0.0,
            "t_peak_in_band": False,
            "lateral_bow": 0.0,
            "max_perp_dev_px": 0.0,
            "peak_v_px_s": 0.0,
            "mean_v_px_s": 0.0,
            "fitts_id_bits": 0.0,
            "tremor_8_12hz_ratio": 0.0,
            "has_corrective_submovement": False,
        }

    dur = float(ts[-1] - ts[0])
    dx_all = float(xs[-1] - xs[0])
    dy_all = float(ys[-1] - ys[0])
    chord = math.hypot(dx_all, dy_all)
    seg = np.hypot(np.diff(xs), np.diff(ys))
    path_len = float(np.sum(seg))
    path_ratio = path_len / chord if chord > 1e-6 else 1.0

    # Max perpendicular deviation from the start->end chord.
    if chord > 1e-6:
        ux, uy = dx_all / chord, dy_all / chord
        rx = xs - xs[0]
        ry = ys - ys[0]
        perp = np.abs(rx * (-uy) + ry * ux)
        max_perp = float(np.max(perp))
        lateral_bow = max_perp / chord
    else:
        max_perp = 0.0
        lateral_bow = 0.0

    vel = sliding_window_velocity(xs, ys, ts, window_s=_VEL_WINDOW_S)
    peak_v = float(np.max(vel)) if vel.size else 0.0
    mean_v = path_len / dur if dur > 1e-9 else 0.0

    # Primary ballistic stroke time-to-peak velocity fraction (25 ms sliding-window
    # velocity, measured from movement onset to primary stroke termination at <12%
    # peak speed so corrective homing tails do not distort primary stroke asymmetry).
    if dur > 1e-9 and vel.size >= 3:
        v_min = float(np.min(vel))
        v_max = float(np.max(vel))
        if v_max <= 1e-9 or (v_max - v_min) / v_max < 0.03:
            # Constant-velocity robotic motion has no ballistic acceleration bell.
            t_peak = 0.0
        else:
            pk = int(np.argmax(vel))
            t_primary_end = float(ts[-1])
            for idx in range(pk + 1, len(vel)):
                if float(vel[idx]) < 0.12 * v_max:
                    t_primary_end = float(ts[idx])
                    break
            primary_dur = t_primary_end - float(ts[0])
            t_peak = float((ts[pk] - ts[0]) / primary_dur) if primary_dur > 1e-9 else 0.0
    else:
        t_peak = 0.0

    t_peak_in_band = _T_PEAK_BAND[0] <= t_peak <= _T_PEAK_BAND[1]
    fitts_id = math.log2(chord / max(1.0, float(target_width)) + 1.0)
    tremor_ratio = tremor_spectral_ratio(xs, ys, ts)
    pts_list = [(float(xs[i]), float(ys[i]), float(ts[i])) for i in range(n)]
    has_corr = bool(has_corrective_submovement(pts_list))

    return {
        "n_points": int(n),
        "duration_s": round(dur, 4),
        "chord_px": round(chord, 2),
        "path_length_px": round(path_len, 2),
        "path_ratio": round(path_ratio, 5),
        "is_straight": bool(path_ratio < 1.003),
        "t_peak": round(t_peak, 4),
        "t_peak_in_band": bool(t_peak_in_band),
        "lateral_bow": round(lateral_bow, 5),
        "max_perp_dev_px": round(max_perp, 2),
        "peak_v_px_s": round(peak_v, 1),
        "mean_v_px_s": round(mean_v, 1),
        "fitts_id_bits": round(fitts_id, 4),
        "tremor_8_12hz_ratio": round(tremor_ratio, 4),
        "has_corrective_submovement": has_corr,
    }


# --------------------------------------------------------------------------- #
# Trajectory generators for the 3 benchmark models
# --------------------------------------------------------------------------- #
def _generate_linear_robot(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    poll_hz: float,
    speed_px_s: float = 950.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    """Uniform-step constant-velocity straight line (control #1)."""
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    dist = math.hypot(x1 - x0, y1 - y0)
    dur = max(0.08, dist / max(50.0, speed_px_s))
    # Classic uniform round-ms step timer (10 ms = 100 Hz; or poll grid).
    dt = 0.010
    n = max(4, int(round(dur / dt)) + 1)
    ts = np.round(np.linspace(0.0, (n - 1) * dt, n), 6)
    u = np.linspace(0.0, 1.0, n)
    xs = x0 + u * (x1 - x0)
    ys = y0 + u * (y1 - y0)
    # Coalesced 60 Hz display view
    n_c = max(3, int(round(ts[-1] * 60.0)) + 1)
    tc = np.linspace(0.0, float(ts[-1]), n_c)
    coalesced = [
        (float(round(np.interp(t, ts, xs))), float(round(np.interp(t, ts, ys))), float(t))
        for t in tc
    ]
    return xs, ys, ts, coalesced


def _generate_windmouse(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    """Naive WindMouse random walk with white round-ms step timing (control #2)."""
    rng = np.random.default_rng(seed)
    pts = wind_mouse_path(start[0], start[1], end[0], end[1], seed=seed)
    arr = np.asarray(pts, dtype=float)
    n = len(arr)
    if n < 2:
        arr = np.array([[start[0], start[1]], [end[0], end[1]]], dtype=float)
        n = 2
    dts = np.round(rng.uniform(6.0, 14.0, n - 1)) / 1000.0
    ts = np.concatenate([[0.0], np.cumsum(dts)])
    xs, ys = arr[:, 0], arr[:, 1]
    dur = float(ts[-1])
    n_c = max(3, int(round(dur * 60.0)) + 1)
    tc = np.linspace(0.0, dur, n_c)
    coalesced = [
        (float(round(np.interp(t, ts, xs))), float(round(np.interp(t, ts, ys))), float(t))
        for t in tc
    ]
    return xs, ys, ts, coalesced


def _generate_sigma_lognormal(
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    persona_id: str,
    version: str,
    seed: int,
    poll_hz: float,
    target_width: float,
    device: InputDevice = InputDevice.MOUSE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    """Plamondon Sigma-Lognormal v4 trajectory + physical device & coalesced streams."""
    base_persona = resolve_persona(version, persona_id)
    persona = apply_speed(base_persona, "skilled")
    motor = replace(
        _persona_motor(persona),
        device=device,
        terminal_dwell=False,  # isolate aimed movement timing for Fitts & t_peak accuracy
    )
    ideal = generate_path(
        float(start[0]),
        float(start[1]),
        float(end[0]),
        float(end[1]),
        params=motor,
        seed=seed,
        target_width=float(target_width),
    )
    # Physical high-rate USB device stream (125 / 500 / 1,000 Hz)
    raw_stream = to_device_stream(
        ideal, params=persona, seed=seed, poll_hz=float(poll_hz), observe=False, device=device
    )
    # Browser display-frame coalesced stream (~60-125 Hz pointermove)
    obs_stream = to_device_stream(
        ideal, params=persona, seed=seed, poll_hz=float(poll_hz), observe=True, device=device
    )
    arr = np.asarray(raw_stream, dtype=float)
    xs, ys, ts = arr[:, 0], arr[:, 1], arr[:, 2]
    coalesced = [(float(x), float(y), float(t)) for x, y, t in obs_stream]
    return xs, ys, ts, coalesced


# --------------------------------------------------------------------------- #
# Public simulation API
# --------------------------------------------------------------------------- #
def simulate_single_reach(
    model: str,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    persona_id: str = "subject_01",
    version: str = "v4",
    seed: int = 42,
    poll_hz: float = 500.0,
    target_width: float = 40.0,
) -> dict[str, Any]:
    """Simulate a single point-to-point reach and return points, coalesced stream, and metrics."""
    model_name = str(model).strip().lower()
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {list(MODELS)}")

    if model_name == "linear_robot":
        xs, ys, ts, coalesced = _generate_linear_robot(start, end, poll_hz=poll_hz)
    elif model_name == "windmouse":
        xs, ys, ts, coalesced = _generate_windmouse(start, end, seed=int(seed))
    else:
        xs, ys, ts, coalesced = _generate_sigma_lognormal(
            start,
            end,
            persona_id=persona_id,
            version=version,
            seed=int(seed),
            poll_hz=float(poll_hz),
            target_width=float(target_width),
        )

    vel = sliding_window_velocity(xs, ys, ts, window_s=_VEL_WINDOW_S)
    metrics = reach_metrics(xs, ys, ts, target_width=float(target_width))
    points = [
        {
            "x": round(float(xs[i]), 2),
            "y": round(float(ys[i]), 2),
            "t": round(float(ts[i]), 5),
            "v": round(float(vel[i]), 1),
        }
        for i in range(len(ts))
    ]
    coalesced_json = [
        {"x": round(float(x), 2), "y": round(float(y), 2), "t": round(float(t), 5)}
        for x, y, t in coalesced
    ]
    return {
        "model": model_name,
        "version": version if model_name == "sigma_lognormal_v4" else None,
        "persona_id": persona_id,
        "seed": int(seed),
        "poll_hz": float(poll_hz),
        "target_width": float(target_width),
        "start": [float(start[0]), float(start[1])],
        "end": [float(end[0]), float(end[1])],
        "points": points,
        "coalesced": coalesced_json,
        "metrics": metrics,
    }


def simulate_typing(
    text: str,
    *,
    persona_id: str = "subject_01",
    seed: int = 42,
    version: str = "v4",
) -> dict[str, Any]:
    """Simulate a keystroke timing trace with 1/f IKI, rollover, and typo bursts."""
    persona = resolve_persona(version, persona_id)
    plan = type_plan(text, params=persona, seed=int(seed), strict=False)
    committed = committed_text(plan)
    dwells = dwell_series(plan)
    ikis = iki_series(plan)
    dur_s = float(plan[-1].up_t - plan[0].down_t) if plan else 0.0
    n_events = len(plan)
    n_errors = sum(1 for e in plan if e.is_error)
    n_backspaces = sum(1 for e in plan if e.is_backspace)
    iki_mean = float(np.mean(ikis)) if ikis else 0.0
    iki_sd = float(np.std(ikis)) if ikis else 0.0
    iki_cv = iki_sd / iki_mean if iki_mean > 1e-9 else 0.0
    dwell_mean = float(np.mean(dwells)) if dwells else 0.0
    wpm = (len(committed) / 5.0) / (dur_s / 60.0) if dur_s > 1e-6 else 0.0
    alpha_val: float | None = None
    if len(ikis) >= 32:
        try:
            alpha_val = round(float(dfa_alpha(ikis)), 4)
        except ValueError:
            alpha_val = None

    events = [
        {
            "char": e.char,
            "down_t": round(float(e.down_t), 5),
            "up_t": round(float(e.up_t), 5),
            "is_error": bool(e.is_error),
            "is_backspace": bool(e.is_backspace),
        }
        for e in plan
    ]
    return {
        "text": text,
        "committed_text": committed,
        "persona_id": persona_id,
        "version": version,
        "seed": int(seed),
        "events": events,
        "metrics": {
            "n_events": int(n_events),
            "n_chars": len(committed),
            "duration_s": round(dur_s, 4),
            "wpm": round(wpm, 1),
            "iki_mean_ms": round(iki_mean, 2),
            "iki_sd_ms": round(iki_sd, 2),
            "iki_cv": round(iki_cv, 4),
            "dwell_mean_ms": round(dwell_mean, 2),
            "rollover_rate": round(float(rollover_rate(plan)), 4),
            "error_count": int(n_errors),
            "backspace_count": int(n_backspaces),
            "typo_rate": round(n_errors / max(1, n_events), 4),
            "iki_dfa_alpha": alpha_val,
        },
    }


# --------------------------------------------------------------------------- #
# Statistical benchmark harness
# --------------------------------------------------------------------------- #
def _ols_r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def _band_score(value: float, lo: float, hi: float, margin: float) -> float:
    """1.0 inside [lo, hi], linearly decaying to 0.0 over ``margin`` outside."""
    if lo <= value <= hi:
        return 1.0
    dist = lo - value if value < lo else value - hi
    return float(max(0.0, 1.0 - dist / max(margin, 1e-9)))


def _compute_human_likeness_score(m: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Auditable 0-100 biomechanical realism score across 8 independent criteria."""
    # 1. Path ratio in human curved-reach band [1.015, 1.12]
    s_path = _band_score(m["path_ratio"]["median"], 1.015, 1.12, 0.06)
    # 2. Non-straightness: straight_rate near 0
    s_straight = float(max(0.0, min(1.0, 1.0 - m["straight_rate"])))
    # 3. Ballistic velocity asymmetry: fraction of reaches with t_peak in [0.28, 0.50]
    s_tpeak = float(max(0.0, min(1.0, m["t_peak"]["in_band_rate"] / 0.85)))
    # 4. Ergonomic lateral bow in [0.020, 0.090]
    s_bow = _band_score(m["lateral_bow"]["median"], 0.020, 0.090, 0.035)
    # 5. Fitts's Law linear fit R^2 across factorial (D x W) conditions
    s_fitts = float(max(0.0, min(1.0, m["fitts_r2"] / 0.95)))
    # 6. Physiological 8-12 Hz tremor spectral elevation over 20-50 Hz
    s_tremor = float(max(0.0, min(1.0, (m["tremor_8_12hz_ratio"] - 2.0) / 10.0)))
    # 7. Corrective submovement presence (high-ID target homing)
    s_corr = float(max(0.0, min(1.0, m["corrective_submovement_rate"] / 0.55)))
    # 8. Keystroke 1/f variability + population non-linkability
    s_typing = 0.5 * _band_score(m["typing_iki_cv"], 0.35, 0.95, 0.25) + 0.5 * float(
        min(1.0, m["population_min_trait_distance"] / 0.25)
    )

    weights = {
        "path_geometry": 0.12,
        "non_straight": 0.10,
        "ballistic_t_peak": 0.18,
        "lateral_bow": 0.10,
        "fitts_law_r2": 0.18,
        "tremor_spectrum": 0.10,
        "corrective_submovements": 0.10,
        "typing_and_population": 0.12,
    }
    subscores = {
        "path_geometry": round(s_path * 100.0, 1),
        "non_straight": round(s_straight * 100.0, 1),
        "ballistic_t_peak": round(s_tpeak * 100.0, 1),
        "lateral_bow": round(s_bow * 100.0, 1),
        "fitts_law_r2": round(s_fitts * 100.0, 1),
        "tremor_spectrum": round(s_tremor * 100.0, 1),
        "corrective_submovements": round(s_corr * 100.0, 1),
        "typing_and_population": round(s_typing * 100.0, 1),
    }
    total = (
        weights["path_geometry"] * s_path
        + weights["non_straight"] * s_straight
        + weights["ballistic_t_peak"] * s_tpeak
        + weights["lateral_bow"] * s_bow
        + weights["fitts_law_r2"] * s_fitts
        + weights["tremor_spectrum"] * s_tremor
        + weights["corrective_submovements"] * s_corr
        + weights["typing_and_population"] * s_typing
    ) * 100.0
    return round(float(total), 1), subscores


def _summary_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    q25, q50, q75 = (float(v) for v in np.percentile(arr, [25.0, 50.0, 75.0]))
    return {
        "median": round(q50, 4),
        "mean": round(float(arr.mean()), 4),
        "iqr": round(q75 - q25, 4),
    }


def benchmark_models(
    *,
    n_reaches: int = 60,
    n_personas: int = 8,
    seed: int = 42,
    poll_rates: tuple[float, ...] = POLL_RATES,
) -> dict[str, Any]:
    """Benchmark ``linear_robot``, ``windmouse``, and ``sigma_lognormal_v4``.

    Evaluates ``n_reaches`` Fitts-varied pointing tasks across ``n_personas``
    distinct subjects and ``poll_rates`` (125 / 500 / 1,000 Hz), plus cohort
    typing dynamics and population non-linkability.
    """
    n_reaches = max(6, int(n_reaches))
    n_personas = max(2, int(n_personas))
    rng = np.random.default_rng(int(seed))
    persona_ids = [f"bench-subject-{i:02d}" for i in range(n_personas)]
    pop_min_dist = cohort_min_distance("v4", persona_ids)

    # Pre-generate identical ISO 9241-9 factorial (D x W) pointing tasks across
    # all three models so comparisons are strictly paired and probe Fitts's Law
    # independently along both amplitude D and target width W.
    tasks: list[tuple[int, tuple[float, float], tuple[float, float], float, float, str, int]] = []
    fitts_conditions: list[tuple[float, float]] = [
        (d, w) for d in (180.0, 480.0, 900.0) for w in (12.0, 36.0, 120.0)
    ]
    for i in range(n_reaches):
        cond_idx = i % len(fitts_conditions)
        dist, w = fitts_conditions[cond_idx]
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        x0 = float(rng.uniform(140.0, 900.0))
        y0 = float(rng.uniform(140.0, 540.0))
        x1 = x0 + dist * math.cos(ang)
        y1 = y0 + dist * math.sin(ang)
        hz = float(poll_rates[i % len(poll_rates)])
        pid = persona_ids[i % n_personas]
        reach_seed = int(seed * 1009 + i * 37 + 7)
        tasks.append((cond_idx, (x0, y0), (x1, y1), w, hz, pid, reach_seed))

    results: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        path_ratios: list[float] = []
        straight_flags: list[bool] = []
        t_peaks: list[float] = []
        t_peak_in_band: list[bool] = []
        bows: list[float] = []
        peak_vs: list[float] = []
        tremor_ratios: list[float] = []
        cond_durations: dict[int, list[float]] = {}
        cond_id_bits: dict[int, float] = {}
        corrective_flags: list[bool] = []

        for cond_idx, start, end, w, hz, pid, rseed in tasks:
            sim = simulate_single_reach(
                model,
                start,
                end,
                persona_id=pid,
                version="v4",
                seed=rseed,
                poll_hz=hz,
                target_width=w,
            )
            rm = sim["metrics"]
            path_ratios.append(float(rm["path_ratio"]))
            straight_flags.append(bool(rm["is_straight"]))
            t_peaks.append(float(rm["t_peak"]))
            t_peak_in_band.append(bool(rm["t_peak_in_band"]))
            bows.append(float(rm["lateral_bow"]))
            peak_vs.append(float(rm["peak_v_px_s"]))
            tremor_ratios.append(float(rm["tremor_8_12hz_ratio"]))
            cond_durations.setdefault(cond_idx, []).append(float(rm["duration_s"]))
            cond_id_bits[cond_idx] = float(rm["fitts_id_bits"])
            corrective_flags.append(bool(rm["has_corrective_submovement"]))

        # Typing metrics per model across the cohort.
        if model == "linear_robot":
            # Constant 90 ms macro typing: zero IKI variance, zero typos.
            typing_iki_cv = 0.0
            typing_typo_rate = 0.0
            min_dist = 0.0
        elif model == "windmouse":
            # Naive white uniform typing [60, 180] ms, no errors.
            trng = np.random.default_rng(int(seed) + 99)
            white_iki = trng.uniform(60.0, 180.0, size=240)
            typing_iki_cv = float(white_iki.std() / white_iki.mean())
            typing_typo_rate = 0.0
            min_dist = 0.0
        else:
            cvs: list[float] = []
            typos: list[float] = []
            for idx, pid in enumerate(persona_ids):
                t_sim = simulate_typing(
                    DEFAULT_BENCHMARK_TEXT,
                    persona_id=pid,
                    seed=int(seed + idx * 101),
                    version="v4",
                )
                cvs.append(float(t_sim["metrics"]["iki_cv"]))
                typos.append(float(t_sim["metrics"]["typo_rate"]))
            typing_iki_cv = float(np.mean(cvs))
            typing_typo_rate = float(np.mean(typos))
            min_dist = float(pop_min_dist)

        pr_stats = _summary_stats(path_ratios)
        tp_arr = np.asarray(t_peaks, dtype=float)
        bow_arr = np.asarray(bows, dtype=float)
        pv_arr = np.asarray(peak_vs, dtype=float)
        cond_keys = sorted(cond_durations)
        fitts_x = np.asarray([cond_id_bits[k] for k in cond_keys], dtype=float)
        fitts_y = np.asarray([float(np.mean(cond_durations[k])) for k in cond_keys], dtype=float)
        fitts_r2 = _ols_r2(fitts_x, fitts_y)

        entry: dict[str, Any] = {
            "path_ratio": pr_stats,
            "straight_rate": round(float(np.mean(straight_flags)), 4),
            "t_peak": {
                "median": round(float(np.median(tp_arr)), 4),
                "mean": round(float(np.mean(tp_arr)), 4),
                "in_band_rate": round(float(np.mean(t_peak_in_band)), 4),
            },
            "lateral_bow": {
                "median": round(float(np.median(bow_arr)), 5),
                "mean": round(float(np.mean(bow_arr)), 5),
            },
            "peak_v_px_s": {
                "median": round(float(np.median(pv_arr)), 1),
                "mean": round(float(np.mean(pv_arr)), 1),
            },
            "fitts_r2": round(fitts_r2, 4),
            "tremor_8_12hz_ratio": round(float(np.median(tremor_ratios)), 4),
            "corrective_submovement_rate": round(float(np.mean(corrective_flags)), 4),
            "typing_iki_cv": round(typing_iki_cv, 4),
            "typing_typo_rate": round(typing_typo_rate, 4),
            "population_min_trait_distance": round(min_dist, 4),
        }
        score, subscores = _compute_human_likeness_score(entry)
        entry["overall_human_likeness_score"] = score
        entry["subscores"] = subscores
        results[model] = entry

    return {
        "package": "human-kinematics",
        "version": "1.0.0",
        "config": {
            "n_reaches": n_reaches,
            "n_personas": n_personas,
            "seed": int(seed),
            "poll_rates_hz": [float(hz) for hz in poll_rates],
            "velocity_window_ms": 25.0,
            "t_peak_target_band": list(_T_PEAK_BAND),
        },
        "models": results,
    }
