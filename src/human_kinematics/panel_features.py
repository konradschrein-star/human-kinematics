"""Kinematic and spectral feature extractors for trajectory & keystroke analysis.

Implements two established HCI / behavioral-biometrics feature families:

* :func:`mouse_features` — BeCAPTCHA-Mouse-style global trajectory feature
  vector (Acien et al., 2020): velocity, acceleration, jerk, curvature, turning
  angle histogram, pause fraction, submovement count, path efficiency, 1/f
  spectral slope and DFA of speed, plus neuromotor descriptors (8-12 Hz tremor
  concentration/bandpower/non-stationarity, 2/3 power-law exponent, ballistic
  asymmetry, corrective submovement presence).

* :func:`keystroke_features` — TypeNet-style summary (Acien et al., 2021) of
  per-keystroke dwell (hold), down-to-down IKI, and up-to-down flight dynamics.

Both extractors are amplitude- and length-invariant summaries; kinematic
derivatives are computed on a uniform-time resample (:func:`resample_uniform`).
Pure ``numpy`` plus read-only analysis helpers.
"""

from __future__ import annotations

import math

import numpy as np

from .noise import autocorr, dfa_alpha, spectral_slope
from .sigma_lognormal import (
    count_submovements,
    has_corrective_submovement,
    peak_velocity_fraction,
    power_law_beta,
    tremor_bandpower,
    tremor_concentration,
    tremor_envelope_nonstationarity,
)

__all__ = [
    "Trajectory",
    "RESAMPLE_HZ",
    "MOUSE_FEATURE_NAMES",
    "KEYSTROKE_FEATURE_NAMES",
    "as_trajectory",
    "coalesce_observed",
    "resample_uniform",
    "mouse_features",
    "mouse_feature_vector",
    "keystroke_features",
    "keystroke_feature_vector",
]

Trajectory = np.ndarray  # shape (n, 3): columns x, y, t (seconds)

# Uniform resample grid for kinematic derivatives (Hz); Nyquist 50 Hz resolves
# the 8-12 Hz physiological tremor band cleanly.
RESAMPLE_HZ = 100.0

_ANGLE_BINS = 8


# --------------------------------------------------------------------------- #
# Small robust-statistics helpers
# --------------------------------------------------------------------------- #
def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def _mean(x: np.ndarray) -> float:
    x = _finite(x)
    return float(x.mean()) if x.size else 0.0


def _std(x: np.ndarray) -> float:
    x = _finite(x)
    return float(x.std()) if x.size else 0.0


def _cv(x: np.ndarray) -> float:
    x = _finite(x)
    if x.size == 0:
        return 0.0
    m = float(x.mean())
    return float(x.std() / m) if abs(m) > 1e-12 else 0.0


def _skew(x: np.ndarray) -> float:
    x = _finite(x)
    if x.size < 3:
        return 0.0
    sd = float(x.std())
    if sd == 0.0:
        return 0.0
    return float(np.mean(((x - x.mean()) / sd) ** 3))


def _p(x: np.ndarray, q: float) -> float:
    x = _finite(x)
    return float(np.percentile(x, q)) if x.size else 0.0


# --------------------------------------------------------------------------- #
# Trajectory conditioning
# --------------------------------------------------------------------------- #
def as_trajectory(points: list[tuple[float, float, float]] | np.ndarray) -> Trajectory:
    """Coerce a point sequence into a float ``(n, 3)`` array with ``t[0] = 0``."""
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("trajectory must be an (n, 3) array of (x, y, t)")
    arr = arr[:, :3].copy()
    arr[:, 2] -= arr[0, 2]
    return arr


def _dedupe_time(traj: Trajectory) -> Trajectory:
    """Drop samples whose timestamp does not strictly advance."""
    t = traj[:, 2]
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    return traj[keep]


def coalesce_observed(traj: Trajectory, hz: float) -> Trajectory:
    """Resample to a uniform ``hz`` observation grid and round to integer pixels."""
    traj = _dedupe_time(traj)
    if len(traj) < 2:
        return traj
    t = traj[:, 2]
    dur = float(t[-1] - t[0])
    if dur <= 0:
        return traj
    n = max(3, int(round(dur * hz)) + 1)
    grid = np.linspace(t[0], t[-1], n)
    x = np.round(np.interp(grid, t, traj[:, 0]))
    y = np.round(np.interp(grid, t, traj[:, 1]))
    return np.column_stack([x, y, grid])


def resample_uniform(traj: Trajectory, fs: float = RESAMPLE_HZ) -> Trajectory:
    """Linearly resample ``(x, y, t)`` onto a uniform ``fs``-Hz time grid."""
    traj = _dedupe_time(traj)
    if len(traj) < 2:
        return traj
    t = traj[:, 2]
    dur = float(t[-1] - t[0])
    if dur <= 0:
        return traj
    n = max(3, int(round(dur * fs)) + 1)
    grid = np.linspace(t[0], t[-1], n)
    x = np.interp(grid, t, traj[:, 0])
    y = np.interp(grid, t, traj[:, 1])
    return np.column_stack([x, y, grid])


# --------------------------------------------------------------------------- #
# Mouse feature vector (BeCAPTCHA-Mouse family)
# --------------------------------------------------------------------------- #
MOUSE_FEATURE_NAMES: tuple[str, ...] = (
    "duration",
    "path_length",
    "straightness",
    "speed_mean", "speed_std", "speed_max", "speed_median", "speed_cv", "speed_skew",
    "accel_mean", "accel_std", "accel_max",
    "jerk_mean", "jerk_std", "log_dimensionless_jerk",
    "curv_mean", "curv_std", "curv_max",
    "turning_mean", "turning_std",
    *(f"angle_bin_{i}" for i in range(_ANGLE_BINS)),
    "pause_fraction",
    "n_submovements",
    "peak_velocity_fraction",
    "speed_spectral_slope",
    "speed_dfa_alpha",
    "speed_acf1",
    "tremor_concentration",
    "tremor_bandpower_log",
    "tremor_env_nonstationarity",
    "power_law_beta",
    "power_law_defined",
    "has_corrective",
)


def _curvature(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Discrete curvature ``|x' y'' - y' x''| / (x'^2 + y'^2)^{3/2}`` per sample."""
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    num = np.abs(dx * ddy - dy * ddx)
    den = (dx * dx + dy * dy) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(den > 1e-12, num / den, 0.0)
    return k


def mouse_features(points: list[tuple[float, float, float]] | np.ndarray) -> dict[str, float]:
    """Extract the BeCAPTCHA-Mouse-style global feature vector for one trajectory."""
    traj = as_trajectory(points)
    native = _dedupe_time(traj)
    feats: dict[str, float] = {name: 0.0 for name in MOUSE_FEATURE_NAMES}

    if len(native) < 4:
        return feats

    rs = resample_uniform(traj)
    x, y, t = rs[:, 0], rs[:, 1], rs[:, 2]
    dt = 1.0 / RESAMPLE_HZ
    dur = float(t[-1] - t[0])

    dx = np.diff(x)
    dy = np.diff(y)
    seg = np.hypot(dx, dy)
    path_len = float(seg.sum())
    straight = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))

    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    speed = np.hypot(vx, vy)
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    accel = np.hypot(ax, ay)
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    jerk = np.hypot(jx, jy)

    feats["duration"] = dur
    feats["path_length"] = path_len
    feats["straightness"] = straight / path_len if path_len > 1e-9 else 0.0

    feats["speed_mean"] = _mean(speed)
    feats["speed_std"] = _std(speed)
    feats["speed_max"] = float(speed.max()) if speed.size else 0.0
    feats["speed_median"] = _p(speed, 50)
    feats["speed_cv"] = _cv(speed)
    feats["speed_skew"] = _skew(speed)

    feats["accel_mean"] = _mean(accel)
    feats["accel_std"] = _std(accel)
    feats["accel_max"] = float(accel.max()) if accel.size else 0.0

    feats["jerk_mean"] = _mean(jerk)
    feats["jerk_std"] = _std(jerk)
    peak_speed = float(speed.max()) if speed.size else 0.0
    if peak_speed > 1e-9 and dur > 0:
        dj = (dur**3 / peak_speed**2) * _mean(jerk**2)
        feats["log_dimensionless_jerk"] = float(math.log(dj)) if dj > 0 else 0.0

    curv = _curvature(x, y)
    feats["curv_mean"] = _mean(curv)
    feats["curv_std"] = _std(curv)
    feats["curv_max"] = float(curv.max()) if curv.size else 0.0

    ang = np.arctan2(dy, dx)
    dang = np.diff(ang)
    dang = (dang + math.pi) % (2 * math.pi) - math.pi
    feats["turning_mean"] = _mean(np.abs(dang))
    feats["turning_std"] = _std(dang)

    moving = seg > 1e-9
    if np.any(moving):
        hist, _ = np.histogram(ang[moving], bins=_ANGLE_BINS, range=(-math.pi, math.pi))
        frac = hist / max(1, hist.sum())
        for i in range(_ANGLE_BINS):
            feats[f"angle_bin_{i}"] = float(frac[i])

    smax = float(speed.max()) if speed.size else 0.0
    if smax > 0:
        feats["pause_fraction"] = float(np.mean(speed < 0.05 * smax))

    native_list = [(float(row[0]), float(row[1]), float(row[2])) for row in native]
    speed_list = list(speed)

    def _safe(fn, default: float = 0.0) -> float:
        try:
            v = float(fn())
            return v if math.isfinite(v) else default
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return default

    feats["n_submovements"] = _safe(lambda: count_submovements(native_list), 1.0)
    feats["peak_velocity_fraction"] = _safe(lambda: peak_velocity_fraction(native_list))
    if len(speed_list) >= 8:
        feats["speed_spectral_slope"] = _safe(lambda: spectral_slope(speed_list))
    if len(speed_list) >= 16:
        feats["speed_dfa_alpha"] = _safe(lambda: dfa_alpha(speed_list))
    if len(speed_list) >= 2:
        feats["speed_acf1"] = _safe(lambda: autocorr(speed_list, 1))
    feats["tremor_concentration"] = _safe(lambda: tremor_concentration(native_list))
    bp = _safe(lambda: tremor_bandpower(native_list))
    feats["tremor_bandpower_log"] = float(math.log1p(max(0.0, bp)))
    feats["tremor_env_nonstationarity"] = _safe(
        lambda: tremor_envelope_nonstationarity(native_list))
    plb = _safe(lambda: power_law_beta(native_list), float("nan"))
    if math.isfinite(plb):
        feats["power_law_beta"] = float(plb)
        feats["power_law_defined"] = 1.0
    feats["has_corrective"] = 1.0 if _safe(
        lambda: 1.0 if has_corrective_submovement(native_list) else 0.0
    ) else 0.0

    for k, v in feats.items():
        if not math.isfinite(v):
            feats[k] = 0.0
    return feats


def mouse_feature_vector(points: list[tuple[float, float, float]] | np.ndarray) -> np.ndarray:
    d = mouse_features(points)
    return np.array([d[name] for name in MOUSE_FEATURE_NAMES], dtype=float)


# --------------------------------------------------------------------------- #
# Keystroke feature vector (TypeNet family)
# --------------------------------------------------------------------------- #
KEYSTROKE_FEATURE_NAMES: tuple[str, ...] = (
    "dwell_mean", "dwell_std", "dwell_median", "dwell_min", "dwell_max",
    "dwell_range", "dwell_cv", "dwell_skew", "dwell_p25", "dwell_p75",
    "iki_mean", "iki_std", "iki_median", "iki_min", "iki_max",
    "iki_range", "iki_cv", "iki_skew", "iki_p25", "iki_p75",
    "flight_mean", "flight_std", "flight_cv",
    "dwell_iki_ratio",
    "iki_acf1",
    "iki_neg_fraction",
    "n_keys",
)


def keystroke_features(
    dwell_ms: list[float] | np.ndarray,
    iki_ms: list[float] | np.ndarray,
    flight_ms: list[float] | np.ndarray | None = None,
) -> dict[str, float]:
    """TypeNet-style summary of one typing instance's keystroke dynamics."""
    d = np.asarray(dwell_ms, dtype=float)
    k = np.asarray(iki_ms, dtype=float)
    feats: dict[str, float] = {name: 0.0 for name in KEYSTROKE_FEATURE_NAMES}

    if d.size:
        feats.update(
            dwell_mean=_mean(d), dwell_std=_std(d), dwell_median=_p(d, 50),
            dwell_min=float(_finite(d).min()) if _finite(d).size else 0.0,
            dwell_max=float(_finite(d).max()) if _finite(d).size else 0.0,
            dwell_cv=_cv(d), dwell_skew=_skew(d), dwell_p25=_p(d, 25), dwell_p75=_p(d, 75),
        )
        feats["dwell_range"] = feats["dwell_max"] - feats["dwell_min"]
    if k.size:
        feats.update(
            iki_mean=_mean(k), iki_std=_std(k), iki_median=_p(k, 50),
            iki_min=float(_finite(k).min()) if _finite(k).size else 0.0,
            iki_max=float(_finite(k).max()) if _finite(k).size else 0.0,
            iki_cv=_cv(k), iki_skew=_skew(k), iki_p25=_p(k, 25), iki_p75=_p(k, 75),
        )
        feats["iki_range"] = feats["iki_max"] - feats["iki_min"]
        feats["iki_neg_fraction"] = float(np.mean(_finite(k) < 0.0)) if _finite(k).size else 0.0
        if k.size >= 4:
            feats["iki_acf1"] = float(autocorr(list(_finite(k)), 1))
    if flight_ms is not None:
        fl = np.asarray(flight_ms, dtype=float)
        if fl.size:
            feats.update(flight_mean=_mean(fl), flight_std=_std(fl), flight_cv=_cv(fl))
    if feats["iki_mean"] != 0.0:
        feats["dwell_iki_ratio"] = feats["dwell_mean"] / feats["iki_mean"]
    feats["n_keys"] = float(d.size)

    for name, v in feats.items():
        if not math.isfinite(v):
            feats[name] = 0.0
    return feats


def keystroke_feature_vector(
    dwell_ms: list[float] | np.ndarray,
    iki_ms: list[float] | np.ndarray,
    flight_ms: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    d = keystroke_features(dwell_ms, iki_ms, flight_ms)
    return np.array([d[name] for name in KEYSTROKE_FEATURE_NAMES], dtype=float)
