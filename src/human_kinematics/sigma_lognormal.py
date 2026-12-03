"""Neuromotor cursor-path core (Plamondon Sigma-Lognormal trajectory model).

A physiologically grounded point-to-point movement generator. Each aimed reach
is synthesized as the superposition of time-shifted lognormal stroke velocity
profiles (Plamondon, 1995), which intrinsically produces:

  * an asymmetric velocity bell (rapid rise, slow decay) peaking at a fraction
    ``tau`` of movement time (~0.30-0.44),
  * a ballistic primary submovement that undershoots to 85-95% of the target
    amplitude plus Poisson-count corrective submovements (Fitts-scaled),
  * the 2/3 power law (tangential speed slows through curvature; Lacquaniti,
    Terzuolo & Viviani 1983),
  * Harris-Wolpert signal-dependent noise (positional variance scales with
    instantaneous speed),
  * an 8-12 Hz physiological tremor that is subject-consistent yet
    cross-subject un-linkable, and
  * Ornstein-Uhlenbeck idle micro-drift when near-stationary.

Deterministic given ``(params, seed)``. Structure and signal-dependent noise
are driven by the run ``seed``; the tremor realization is driven by
``params.persona_seed``. ``numpy`` only (no SciPy).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field, replace
from enum import StrEnum
from statistics import NormalDist

import numpy as np

from .latent import latent_multiplier

__all__ = [
    "Path",
    "InputDevice",
    "MotorParams",
    "Stroke",
    "sigma_lognormal_velocity",
    "exponential_coasting_flick",
    "generate_saccadic_drift",
    "generate_idle",
    "generate_path",
    "reach_floor_constants",
    "reach_floor_seconds",
    "velocity_series",
    "peak_velocity_fraction",
    "count_submovements",
    "has_corrective_submovement",
    "power_law_beta",
    "tremor_bandpower",
    "tremor_concentration",
    "tremor_speed_coupling",
    "tremor_envelope_nonstationarity",
]

Path = list[tuple[float, float, float]]


class InputDevice(StrEnum):
    """Physical input device producing motor movement."""

    MOUSE = "mouse"
    TRACKPAD = "trackpad"
    TOUCH = "touch"


def _persona_unit01(persona_seed: int, tag: int) -> float:
    """Stable value in ``[0, 1)`` from a subject seed and integer tag."""
    m = (1 << 64) - 1
    x = (int(persona_seed) ^ int(tag)) & m
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    x = (x ^ (x >> 31)) & m
    return float(x & 0xFFFFFFFF) / float(1 << 32)


# --------------------------------------------------------------------------- #
# Motor parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MotorParams:
    """Per-subject motor constants driving the Sigma-Lognormal neuromotor core.

    ``persona_seed`` fixes the physiological tremor realization (consistent
    within a subject, independent across subjects); the run ``seed`` passed to
    :func:`generate_path` fixes trial-to-trial variability and noise.
    """

    persona_seed: int = 0
    peak_velocity: float = 4000.0                # px/s soft ceiling on peak speed
    peak_velocity_jitter: float = 0.12           # trial-to-trial fractional peak-speed jitter
    peak_velocity_ref_amplitude: float = 600.0   # px — amplitude at which cap == peak_velocity
    peak_velocity_amp_exp: float = 0.6           # cap ~ (A/A_ref)**exp in [0, 0.77]
    peak_velocity_amp_max: float = 2.6           # hard cap on amplitude scaling multiplier
    tau: float = 0.38                            # velocity-peak time fraction prior
    tau_jitter: float = 0.035                    # trial-to-trial SD jitter on tau
    fitts_a: float = 0.05                        # per-stroke Fitts intercept (s)
    fitts_b: float = 0.038                       # per-stroke Fitts slope (s/bit)
    target_width: float = 24.0                   # Fitts target width W (px)
    reach_a: float | None = None                 # whole-reach Fitts floor intercept (s)
    reach_b: float | None = None                 # whole-reach Fitts floor slope (s/bit)
    reach_jitter: float = 0.16                   # log-SD of per-trial floor factor
    submovement_rate: float = 0.22               # Poisson mean coeff * ID
    undershoot_lo: float = 0.85                  # primary undershoot lower fraction of A
    undershoot_hi: float = 0.95                  # primary undershoot upper fraction of A
    overshoot_rate: float = 0.0                  # prob. primary overshoots then settles
    overshoot_lo: float = 0.03                   # overshoot magnitude lower fraction of A
    overshoot_hi: float = 0.10                   # overshoot magnitude upper fraction of A
    terminal_dwell: bool = False                 # pre-click settle dwell at target
    dwell_ms: float = 55.0                       # inter-submovement dwell mean (lognormal, ms)
    dwell_ms_sd: float = 25.0                    # inter-submovement dwell SD (lognormal, ms)
    arc_bias: float = 0.06                       # signed lateral bow, fraction of segment len
    arc_jitter: float = 0.15                     # per-move bow magnitude jitter
    arc_wiggles: int = 1                         # lateral half-cycles along the segment
    meander_amp: float = 0.030                   # low-frequency lateral meander fraction
    meander_components: int = 4                  # low-frequency harmonics superposed
    meander_drift: float = 0.009                 # end-to-end sub-target lateral drift fraction
    tremor_amp: float = 0.9                      # px physiological tremor amplitude
    tremor_lo: float = 8.0                       # Hz lower tremor band edge
    tremor_hi: float = 12.0                      # Hz upper tremor band edge
    tremor_components: int = 5
    tremor_speed_floor: float = 0.22             # resting tremor amplitude fraction
    tremor_speed_gain: float = 1.55              # speed-coupled tremor amplitude gain
    tremor_wander: float = 0.45                  # slow amplitude-envelope wander depth
    noise_gain: float = 0.06                     # Harris-Wolpert signal-dependent noise gain
    alpha_target: float = 0.9                    # DFA alpha of shared latent s(t)
    latent_noise_gain: float = 0.35              # log-SD of s(t) modulation on SD-noise
    sample_rate: float = 125.0                   # Hz internal integration sample rate
    mass_capture: float = 0.97                   # lognormal CDF mass captured within T
    idle_threshold: float = 3.0                  # px; below this -> OU idle
    idle_duration: float = 0.6                   # s
    ou_theta: float = 6.0                        # OU mean-reversion rate
    ou_sigma: float = 1.8                        # OU diffusion amplitude (px/sqrt(s))
    device: InputDevice = InputDevice.MOUSE
    contact_deformation_variance: float = 0.0    # px^2 touch contact variance
    hesitation: bool = False                     # cognitive hesitation latency before reach
    hesitation_latency_range: tuple[float, float] = (0.180, 0.300)
    reading_drift: bool = False                  # slow idle drift (15-25 px/s) over text
    saccadic_drift_speed_range: tuple[float, float] = (15.0, 25.0)
    _reserved: tuple = field(default=(), repr=False)


# --------------------------------------------------------------------------- #
# Lognormal stroke velocity profile
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stroke:
    """One Plamondon lognormal stroke: amplitude ``D``, log-time ``mu``, spread
    ``sigma``, onset ``t0``."""

    D: float
    mu: float
    sigma: float
    t0: float


def _lognormal_velocity(t: np.ndarray, s: Stroke) -> np.ndarray:
    """Plamondon lognormal velocity profile evaluated on array ``t``."""
    dt = np.asarray(t, dtype=float) - s.t0
    out = np.zeros_like(dt)
    m = dt > 1e-9
    out[m] = (
        s.D
        / (s.sigma * math.sqrt(2.0 * math.pi) * dt[m])
        * np.exp(-((np.log(dt[m]) - s.mu) ** 2) / (2.0 * s.sigma**2))
    )
    return out


def sigma_lognormal_velocity(t: float, strokes: list[Stroke]) -> float:
    """Superimpose lognormal stroke velocity profiles at scalar time ``t``."""
    arr = np.array([t], dtype=float)
    return float(sum(_lognormal_velocity(arr, s)[0] for s in strokes))


def _solve_lognormal_shape(tau: float, mass: float) -> tuple[float, float]:
    """Solve ``(mu_offset, sigma)`` placing the velocity peak at fraction ``tau``
    while capturing ``mass`` of the cumulative area within ``[0, T]``."""
    z = NormalDist().inv_cdf(mass)
    ln_tau = math.log(tau)
    disc = z * z - 4.0 * ln_tau
    sigma = (-z + math.sqrt(disc)) / 2.0
    mu_off = -z * sigma
    return mu_off, sigma


def _build_stroke_samples(
    S: np.ndarray,
    E: np.ndarray,
    duration: float,
    params: MotorParams,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate one lognormal submovement along a curved geometric path."""
    fs = params.sample_rate
    n = max(3, int(round(duration * fs)))
    tau_grid = np.linspace(0.0, duration, n)

    mu_off, sigma = _solve_lognormal_shape(params.tau, params.mass_capture)
    mu = math.log(duration) + mu_off
    v = _lognormal_velocity(tau_grid, Stroke(D=1.0, mu=mu, sigma=sigma, t0=0.0))

    ds = 0.5 * (v[1:] + v[:-1]) * np.diff(tau_grid)
    s = np.concatenate([[0.0], np.cumsum(ds)])

    d = E - S
    seg_len = float(np.linalg.norm(d))
    dense_u = np.linspace(0.0, 1.0, 512)
    base = S[None, :] + dense_u[:, None] * d[None, :]
    arc_bias = max(-_MAX_ARC_BIAS, min(_MAX_ARC_BIAS, params.arc_bias))
    if seg_len > 1e-9 and abs(arc_bias) > 0.0:
        perp = np.array([-d[1], d[0]]) / seg_len
        # Desk ergonomics: when reaching up-and-left, forearm pivot naturally sags +y.
        if d[0] < -20.0 and d[1] < -20.0 and perp[1] < 0.0:
            perp = -perp
        mag_jitter = 1.0 + params.arc_jitter * float(rng.standard_normal())
        mag_jitter = min(1.5, max(0.5, mag_jitter))
        lateral = (
            arc_bias
            * mag_jitter
            * seg_len
            * np.sin(params.arc_wiggles * math.pi * dense_u)
        )
        curve = base + lateral[:, None] * perp[None, :]
    else:
        curve = base

    seg = np.diff(curve, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    total_arc = float(arc[-1])

    if total_arc < 1e-9 or s[-1] < 1e-12:
        pos = np.repeat(S[None, :], n, axis=0)
    else:
        s_scaled = s / s[-1] * total_arc
        px = np.interp(s_scaled, arc, curve[:, 0])
        py = np.interp(s_scaled, arc, curve[:, 1])
        pos = np.column_stack([px, py])

    dt = np.full(n, duration / (n - 1))
    return pos, dt


def _lognormal_seconds(mean: float, sd: float, rng: np.random.Generator) -> float:
    """Method-of-moments positive right-skewed lognormal duration (seconds)."""
    m = max(1e-6, float(mean))
    cv2 = (max(0.0, float(sd)) / m) ** 2
    sigma = math.sqrt(math.log1p(cv2))
    mu = math.log(m) - 0.5 * sigma * sigma
    return float(math.exp(mu + sigma * float(rng.standard_normal())))


def _peak_speed_factor(tau: float, mass: float) -> float:
    """Ratio ``v_peak / (A / T)`` for the lognormal stroke peaking at ``tau``."""
    mu_off, sigma = _solve_lognormal_shape(tau, mass)
    t = np.linspace(0.0, 1.0, 4001)[1:]
    v = _lognormal_velocity(t, Stroke(D=1.0, mu=mu_off, sigma=sigma, t0=0.0))
    area = float(np.trapezoid(v, t))
    if area <= 0.0:
        return 2.36
    return float(v.max() / area)


def _velocity_ceiling(amplitude: float, params: MotorParams) -> float:
    """Amplitude-scaled peak-speed ceiling (Gordon & Ghez 1987; Plamondon ΔΛ scaling)."""
    ref = max(1.0, params.peak_velocity_ref_amplitude)
    mult = (max(amplitude, 1.0) / ref) ** params.peak_velocity_amp_exp
    mult = min(params.peak_velocity_amp_max, max(1.0, mult))
    return params.peak_velocity * mult


def _fitts_movement_time(
    amplitude: float,
    params: MotorParams,
    rng: np.random.Generator,
    *,
    target_width: float | None = None,
) -> float:
    """Shannon-form Fitts's Law movement time ``MT = a + b * log2(A/W + 1)``."""
    width = float(target_width if target_width is not None else params.target_width)
    width = max(1.0, width)
    ident = math.log2(amplitude / width + 1.0)
    mt = params.fitts_a + params.fitts_b * ident
    mt *= float(np.exp(_MT_TRIAL_LOGSD * rng.standard_normal() - 0.5 * _MT_TRIAL_LOGSD**2))
    mt = max(
        mt,
        _peak_speed_factor(params.tau, params.mass_capture)
        * amplitude
        / _velocity_ceiling(amplitude, params),
    )
    return float(mt)


# --------------------------------------------------------------------------- #
# Curvature / power-law / floor calibration constants
# --------------------------------------------------------------------------- #
_R_MAX = 1.0e6
_R_MIN = 1.0

#: Fitts ID (bits) above which a corrective submovement is likely.
_MIN_ID_FOR_CORRECTION = 3.0

#: Corrective submovement duration compression factor relative to Fitts prediction.
_CORRECTIVE_TIME_COMPRESSION = 0.8

_TAU_PERSONA_RANGE: tuple[float, float] = (0.15, 0.45)
_TAU_PHYSIOLOGICAL_RANGE: tuple[float, float] = (0.30, 0.44)


def _physiological_tau(tau: float) -> float:
    """Affine-remap prior ``movement_time_tau`` onto the physiological peak-time band."""
    lo, hi = _TAU_PERSONA_RANGE
    plo, phi = _TAU_PHYSIOLOGICAL_RANGE
    u = (float(tau) - lo) / (hi - lo)
    u = min(1.0, max(0.0, u))
    return plo + u * (phi - plo)


#: Hard cap on per-stroke lateral bow as a fraction of segment length.
_MAX_ARC_BIAS: float = 0.024

#: Log-SD of per-trial Fitts movement time factor (~20% CV, mean 1).
_MT_TRIAL_LOGSD = 0.20

#: Whole-reach Fitts floor ranges (Card, English & Burr 1978; MacKenzie 1992).
_REACH_A_RANGE: tuple[float, float] = (0.10, 0.19)
_REACH_B_RANGE: tuple[float, float] = (0.075, 0.115)


def _floor_identity(params: MotorParams) -> int:
    """Per-subject key derived from speed-invariant kinematic traits."""
    key = struct.pack(
        "<6d", params.tau, params.submovement_rate, params.overshoot_rate,
        params.undershoot_lo, params.undershoot_hi, params.tremor_lo,
    )
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def reach_floor_constants(params: MotorParams) -> tuple[float, float]:
    """Subject's whole-reach Fitts floor ``(a, b)`` constants."""
    a = params.reach_a
    b = params.reach_b
    ident = _floor_identity(params) if (a is None or b is None) else 0
    if a is None:
        u = _persona_unit01(ident, 0xF1775A)
        a = _REACH_A_RANGE[0] + u * (_REACH_A_RANGE[1] - _REACH_A_RANGE[0])
    if b is None:
        u = _persona_unit01(ident, 0xF1775B)
        b = _REACH_B_RANGE[0] + u * (_REACH_B_RANGE[1] - _REACH_B_RANGE[0])
    return max(0.0, float(a)), max(0.0, float(b))


def reach_floor_seconds(
    amplitude: float, width: float, params: MotorParams, rng: np.random.Generator,
) -> float:
    """Minimum whole-reach movement time ``(a + b * log2(A/W + 1)) * trial_factor``."""
    a, b = reach_floor_constants(params)
    if a <= 0.0 and b <= 0.0:
        return 0.0
    ident = math.log2(max(amplitude, 0.0) / max(1.0, width) + 1.0)
    sd = max(0.0, float(params.reach_jitter))
    factor = float(np.exp(sd * rng.standard_normal() - 0.5 * sd * sd))
    return (a + b * ident) * factor


#: Floor on the 2/3-power-law dt brake multiplier.
_POWERLAW_SLOWDOWN_FLOOR: float = 0.40


def _powerlaw_retiming(pos: np.ndarray) -> np.ndarray:
    """Mean-1, slowdown-only 2/3 power-law multiplier on inter-sample dt.

    Enforces ``v ~ R^(1/3)`` (Lacquaniti, Terzuolo & Viviani 1983) as a brake
    through curves while preserving total stroke duration.
    """
    radius = _radius(pos)
    curved = radius < _R_MAX * 0.5
    r_ref = float(np.median(radius[curved])) if np.any(curved) else _R_MAX
    factor = np.minimum(1.0, (r_ref / radius) ** (1.0 / 3.0))
    factor = np.maximum(factor, _POWERLAW_SLOWDOWN_FLOOR)
    mean = float(factor.mean())
    return factor / mean if mean > 0.0 else np.ones_like(factor)


def _radius(pos: np.ndarray) -> np.ndarray:
    """Local radius of curvature per sample via three-point circumradius."""
    n = len(pos)
    r = np.full(n, _R_MAX)
    if n < 3:
        return r
    a = pos[:-2]
    b = pos[1:-1]
    c = pos[2:]
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ca = np.hypot(*(a - c).T)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (
        b[:, 1] - a[:, 1]
    ) * (c[:, 0] - a[:, 0])
    area = 0.5 * np.abs(cross)
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(area > 1e-9, (ab * bc * ca) / (4.0 * area), _R_MAX)
    r[1:-1] = np.clip(rr, _R_MIN, _R_MAX)
    return r


# --------------------------------------------------------------------------- #
# Physiological tremor (per-subject, cross-subject un-linkable)
# --------------------------------------------------------------------------- #
def _tremor(t: np.ndarray, params: MotorParams) -> np.ndarray:
    """8-12 Hz multi-component physiological tremor returning an ``(n, 2)`` offset."""
    if params.tremor_amp <= 0.0:
        return np.zeros((len(t), 2))
    prng = np.random.default_rng(np.uint64(params.persona_seed) ^ np.uint64(0x9E3779B97F4A7C15))
    k = max(1, params.tremor_components)
    freqs = prng.uniform(params.tremor_lo, params.tremor_hi, k)
    phases = prng.uniform(0.0, 2.0 * math.pi, k)
    amps = prng.uniform(0.5, 1.5, k)
    amps = amps / np.sqrt(np.sum(amps**2))
    axes = prng.uniform(0.0, 2.0 * math.pi, k)
    tx = np.zeros_like(t)
    ty = np.zeros_like(t)
    for i in range(k):
        wave = amps[i] * np.sin(2.0 * math.pi * freqs[i] * t + phases[i])
        tx += math.cos(axes[i]) * wave
        ty += math.sin(axes[i]) * wave
    return params.tremor_amp * np.column_stack([tx, ty])


def exponential_coasting_flick(
    start_pos: np.ndarray,
    direction: np.ndarray,
    v0: float,
    tau: float,
    duration: float,
    sample_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Inertial trackpad coasting flick with decay ``v(t) = v0 * exp(-t / tau)``."""
    n = max(2, int(round(duration * sample_rate)))
    t_grid = np.linspace(0.0, duration, n)
    displacements = v0 * tau * (1.0 - np.exp(-t_grid / tau))
    pos = start_pos[None, :] + displacements[:, None] * direction[None, :]
    dts = np.diff(t_grid)
    return pos, dts


def generate_saccadic_drift(
    x: float,
    y: float,
    duration: float,
    *,
    params: MotorParams,
    seed: int,
    speed_px_s: float | None = None,
) -> Path:
    """Slow natural reading-like idle drift (15-25 px/s) over text regions."""
    rng = np.random.default_rng(seed)
    fs = params.sample_rate
    n = max(3, int(round(duration * fs)))
    dt = 1.0 / fs
    target_speed = (
        float(speed_px_s)
        if speed_px_s is not None
        else float(
            rng.uniform(
                params.saccadic_drift_speed_range[0],
                params.saccadic_drift_speed_range[1],
            )
        )
    )
    heading = float(rng.uniform(-0.15, 0.15))
    vx = target_speed * math.cos(heading)
    vy = target_speed * math.sin(heading)

    out: Path = []
    cur_x, cur_y = float(x), float(y)
    for i in range(n):
        t = i * dt
        jit = float(rng.normal(0.0, 0.20))
        step_x = (vx + jit) * dt
        step_y = (vy + jit * 0.5) * dt
        out.append((cur_x, cur_y, t))
        cur_x += step_x
        cur_y += step_y
    return out


# --------------------------------------------------------------------------- #
# Idle (Ornstein-Uhlenbeck micro-drift)
# --------------------------------------------------------------------------- #
def generate_idle(
    x: float,
    y: float,
    duration: float,
    *,
    params: MotorParams,
    seed: int,
    text_area: bool = False,
) -> Path:
    """Ornstein-Uhlenbeck micro-drift around ``(x, y)`` (or reading drift over text)."""
    if text_area or getattr(params, "reading_drift", False):
        return generate_saccadic_drift(x, y, duration, params=params, seed=seed)
    rng = np.random.default_rng(seed)
    fs = params.sample_rate
    n = max(2, int(round(duration * fs)))
    dt = 1.0 / fs
    mu = np.array([x, y], dtype=float)
    cur = mu.copy()
    out: Path = []
    for i in range(n):
        out.append((float(cur[0]), float(cur[1]), i * dt))
        cur = (
            cur
            + params.ou_theta * (mu - cur) * dt
            + params.ou_sigma * math.sqrt(dt) * rng.standard_normal(2)
        )
    return out


# --------------------------------------------------------------------------- #
# Main path generator
# --------------------------------------------------------------------------- #
def generate_path(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    params: MotorParams,
    seed: int,
    target_width: float | None = None,
    unfamiliar: bool = False,
    hesitation: bool = False,
    text_area: bool = False,
    contact_deformation_variance: float | None = None,
) -> Path:
    """Generate a point-to-point cursor trajectory as ``(x, y, t)`` samples.

    Synthesizes a ballistic Sigma-Lognormal primary submovement plus Fitts-scaled
    corrective submovements, 2/3 power-law curvature retiming, Harris-Wolpert
    signal-dependent noise, speed-coupled 8-12 Hz physiological tremor, and
    low-frequency ergonomic bow/meander. Deterministic given
    ``(params, seed, target_width)``.

    ``target_width`` is the width ``W`` (px) of the acquired target in Fitts's
    Law ``MT = a + b * log2(A/W + 1)``.
    """
    rng = np.random.default_rng(seed)
    floor_params = params
    width = max(
        1.0,
        float(target_width if target_width is not None else params.target_width),
    )
    start = np.array([x0, y0], dtype=float)
    target = np.array([x1, y1], dtype=float)
    amplitude = float(np.linalg.norm(target - start))

    has_hesitation = hesitation or unfamiliar or getattr(params, "hesitation", False)
    hes_rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(0x4845534954415445))
    t_hesitation = (
        float(
            hes_rng.uniform(
                params.hesitation_latency_range[0],
                params.hesitation_latency_range[1],
            )
        )
        if has_hesitation
        else 0.0
    )

    def _apply_hesitation(p: Path) -> Path:
        if t_hesitation <= 0.0 or not p:
            return p
        n_hes = max(2, int(round(t_hesitation * params.sample_rate)))
        hes_times = np.linspace(0.0, t_hesitation, n_hes)
        hes_pts = [(float(p[0][0]), float(p[0][1]), float(ht)) for ht in hes_times[:-1]]
        shifted = [(pt[0], pt[1], pt[2] + t_hesitation) for pt in p]
        return hes_pts + shifted

    if amplitude < params.idle_threshold:
        return _apply_hesitation(
            generate_idle(
                x0, y0, params.idle_duration, params=params, seed=seed, text_area=text_area
            )
        )

    # --- Physical Device Modality: TOUCH ---
    if params.device == InputDevice.TOUCH:
        t_contact = 0.04 + 0.04 * float(rng.uniform(0.0, 1.0))
        var = (
            contact_deformation_variance
            if contact_deformation_variance is not None
            else params.contact_deformation_variance
        )
        if var > 0.0:
            sd = math.sqrt(var)
            dx = float(rng.normal(0.0, sd))
            dy = float(rng.normal(0.0, sd))
            touch_path = [
                (float(start[0]), float(start[1]), 0.0),
                (float(target[0] + dx), float(target[1] + dy), float(t_contact * 0.5)),
                (float(target[0] + dx), float(target[1] + dy), float(t_contact)),
            ]
        else:
            touch_path = [
                (float(start[0]), float(start[1]), 0.0),
                (float(target[0]), float(target[1]), float(t_contact * 0.5)),
                (float(target[0]), float(target[1]), float(t_contact)),
            ]
        return _apply_hesitation(touch_path)

    # --- Physical Device Modality: TRACKPAD (multi-stroke for long reaches > 400 px) ---
    if params.device == InputDevice.TRACKPAD and amplitude > 400.0:
        mid_frac = float(rng.uniform(0.55, 0.70))
        mid_pt = start + mid_frac * (target - start)
        dir_vec = (target - start) / amplitude
        tp_params = replace(params, tremor_amp=params.tremor_amp * 0.45, hesitation=False)
        path1 = generate_path(
            start[0], start[1], mid_pt[0], mid_pt[1],
            params=tp_params, seed=seed, target_width=width,
            hesitation=False,
        )
        t_end1 = path1[-1][2]
        p_release = np.array([path1[-1][0], path1[-1][1]], dtype=float)

        v0 = float(rng.uniform(220.0, 420.0))
        tau_coast = float(rng.uniform(0.035, 0.065))
        coast_dur = float(rng.uniform(0.060, 0.100))
        coast_pos, coast_dts = exponential_coasting_flick(
            p_release, dir_vec, v0, tau_coast, coast_dur, params.sample_rate
        )
        coast_samples: list[tuple[float, float, float]] = []
        cur_t = t_end1
        for idx in range(1, len(coast_pos)):
            cur_t += float(coast_dts[idx - 1])
            coast_samples.append(
                (float(coast_pos[idx, 0]), float(coast_pos[idx, 1]), float(cur_t))
            )

        end_coast_pos = coast_pos[-1] if len(coast_pos) > 0 else p_release
        t_after_coast = coast_samples[-1][2] if coast_samples else t_end1
        lift_pause = float(rng.uniform(0.060, 0.110))

        path2 = generate_path(
            end_coast_pos[0], end_coast_pos[1], target[0], target[1],
            params=tp_params, seed=seed + 1, target_width=width,
            hesitation=False,
        )
        shifted_path2 = [(pt[0], pt[1], pt[2] + t_after_coast + lift_pause) for pt in path2]
        full_trackpad_path = path1 + coast_samples + shifted_path2
        return _apply_hesitation(full_trackpad_path)

    # Trial-to-trial variability in tau and peak velocity.
    tau_eff = float(
        np.clip(
            _physiological_tau(params.tau) + params.tau_jitter * rng.standard_normal(),
            _TAU_PHYSIOLOGICAL_RANGE[0],
            0.45,
        )
    )
    peak_velocity_eff = float(
        np.clip(
            params.peak_velocity * (1.0 + params.peak_velocity_jitter * rng.standard_normal()),
            0.5 * params.peak_velocity,
            1.8 * params.peak_velocity,
        )
    )
    params = replace(params, tau=tau_eff, peak_velocity=peak_velocity_eff)

    ident = math.log2(amplitude / width + 1.0)
    k = int(rng.poisson(params.submovement_rate * ident))
    if params.submovement_rate > 0.0 and ident >= _MIN_ID_FOR_CORRECTION:
        p_floor = 0.85 + 0.10 * _persona_unit01(params.persona_seed, 0xC0FFEE)
        if rng.random() < p_floor:
            k = max(1, k)

    waypoints = [start]
    if rng.random() < params.overshoot_rate:
        over = 1.0 + rng.uniform(params.overshoot_lo, params.overshoot_hi)
        cur = start + over * (target - start)
        waypoints.append(cur)
        for _ in range(k):
            frac = rng.uniform(0.5, 0.9)
            cur = cur + frac * (target - cur)
            waypoints.append(cur)
        waypoints.append(target)
    elif k == 0:
        waypoints.append(target)
    else:
        u = rng.uniform(params.undershoot_lo, params.undershoot_hi)
        cur = start + u * (target - start)
        waypoints.append(cur)
        for i in range(k):
            if i == k - 1:
                nxt = target
            else:
                frac = rng.uniform(0.5, 0.9)
                nxt = cur + frac * (target - cur)
            waypoints.append(nxt)
            cur = nxt

    positions: list[np.ndarray] = []
    dts: list[np.ndarray] = []
    for i in range(len(waypoints) - 1):
        seg_start = waypoints[i]
        seg_end = waypoints[i + 1]
        seg_amp = float(np.linalg.norm(seg_end - seg_start))
        duration = _fitts_movement_time(
            max(seg_amp, 1.0), params, rng, target_width=width,
        )
        if i > 0:
            duration *= _CORRECTIVE_TIME_COMPRESSION
        pos, dt = _build_stroke_samples(seg_start, seg_end, duration, params, rng)
        positions.append(pos)
        dts.append(dt)
        if i < len(waypoints) - 2:
            dwell_s = _lognormal_seconds(
                params.dwell_ms / 1000.0, params.dwell_ms_sd / 1000.0, rng
            )
            dwell_n = max(2, int(round(dwell_s * params.sample_rate)))
            glide_vec = waypoints[i + 2] - seg_end
            glide_norm = float(np.linalg.norm(glide_vec))
            if glide_norm > 1e-6:
                glide_dir = glide_vec / glide_norm
                glide_dist = min(2.0, 0.04 * glide_norm)
                dwell_pos = (
                    seg_end[None, :]
                    + np.linspace(0.0, glide_dist, dwell_n)[:, None] * glide_dir[None, :]
                )
                waypoints[i + 1] = dwell_pos[-1]
            else:
                dwell_pos = np.repeat(seg_end[None, :], dwell_n, axis=0)
            positions.append(dwell_pos)
            dts.append(np.full(dwell_n, dwell_s / dwell_n))

    pos = np.vstack(positions)
    base_dt = np.concatenate(dts)

    # 2/3 power law: slow through curves while preserving total duration.
    dt = base_dt * _powerlaw_retiming(pos)

    # Non-uniform sampling jitter (avoids round-ms synthetic grid).
    dt = dt * np.clip(1.0 + 0.02 * rng.standard_normal(len(dt)), 0.85, 1.15)

    # Whole-reach Fitts floor: stretch short reaches if faster than physiological floor.
    floor_rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(0x5EAC4F100A))
    floor_s = reach_floor_seconds(amplitude, width, floor_params, floor_rng)
    moved_s = float(np.sum(dt[:-1]))
    if moved_s > 1e-9 and floor_s > moved_s:
        dt = dt * (floor_s / moved_s)

    if params.terminal_dwell:
        term_rng = np.random.default_rng(
            np.uint64(seed) ^ np.uint64(0xF1775D0115E771E)
        )
        dwell_term_s = _lognormal_seconds(
            params.dwell_ms / 1000.0, params.dwell_ms_sd / 1000.0, term_rng
        )
        dwell_term_n = max(3, int(round(dwell_term_s * params.sample_rate)))
        term_pos = np.repeat(waypoints[-1][None, :], dwell_term_n, axis=0)
        term_dt = np.full(dwell_term_n, dwell_term_s / dwell_term_n)
        term_dt = term_dt * np.clip(
            1.0 + 0.02 * term_rng.standard_normal(len(term_dt)), 0.85, 1.15
        )
        pos = np.vstack([pos, term_pos])
        dt = np.concatenate([dt, term_dt])

    t = np.concatenate([[0.0], np.cumsum(dt[:-1])])

    # Harris-Wolpert signal-dependent noise modulated by shared 1/f latent.
    step = np.diff(pos, axis=0)
    step_len = np.hypot(step[:, 0], step[:, 1])
    speed_sd = np.zeros(len(pos))
    speed_sd[1:] = params.noise_gain * step_len
    s_mult = np.asarray(
        latent_multiplier(
            len(pos),
            alpha_target=params.alpha_target,
            seed=seed,
            gain=params.latent_noise_gain,
        ),
        dtype=float,
    )
    noise = (speed_sd * s_mult)[:, None] * rng.standard_normal((len(pos), 2))

    # Physiological 8-12 Hz tremor with speed-coupled, non-stationary envelope.
    osc = _tremor(t, params)
    tdiff = np.diff(t)
    tdiff = np.where(tdiff > 1e-9, tdiff, 1e-9)
    inst_speed = np.zeros(len(pos))
    inst_speed[1:] = step_len / tdiff
    smax = float(inst_speed.max())
    speed_norm = inst_speed / smax if smax > 0.0 else inst_speed
    wrng = np.random.default_rng(
        np.uint64(params.persona_seed) ^ np.uint64(0xD1CEF00D1357BEEF)
    )
    n_knots = max(3, len(pos) // 48)
    knots = wrng.uniform(1.0 - params.tremor_wander, 1.0 + params.tremor_wander, n_knots)
    wander = np.interp(
        np.linspace(0.0, float(n_knots - 1), len(pos)),
        np.arange(n_knots, dtype=float),
        knots,
    )
    tremor_env = (params.tremor_speed_floor + params.tremor_speed_gain * speed_norm) * wander
    tremor = osc * tremor_env[:, None]

    # Low-frequency perpendicular path meander preserving endpoints.
    meander = _path_meander(pos, start, target, params, rng)

    out_xy = pos + noise + tremor + meander
    out_xy[0] = start
    out_xy[-1] = waypoints[-1]

    res = [
        (float(out_xy[i, 0]), float(out_xy[i, 1]), float(t[i]))
        for i in range(len(out_xy))
    ]
    return _apply_hesitation(res)


def _path_meander(
    pos: np.ndarray,
    start: np.ndarray,
    target: np.ndarray,
    params: MotorParams,
    rng: np.random.Generator,
) -> np.ndarray:
    """Low-frequency perpendicular meander + lateral drift vanishing at endpoints."""
    axis = target - start
    L = float(np.linalg.norm(axis))
    if L < 1e-6 or params.meander_amp <= 0.0:
        return np.zeros_like(pos)
    perp = np.array([-axis[1], axis[0]]) / L
    proj = (pos - start) @ axis
    u = np.clip(proj / (L * L), 0.0, 1.0)

    k = max(1, int(params.meander_components))
    amp_jit = 1.0 + 0.35 * float(rng.standard_normal())
    amp_jit = min(1.8, max(0.4, amp_jit))
    a1 = rng.uniform(0.7, 1.0)
    lateral = a1 * np.sin(math.pi * u)
    for c in range(2, k + 1):
        max_ac = (0.08 / (c * c)) * a1
        a = rng.uniform(-max_ac, max_ac)
        lateral += a * np.sin(c * math.pi * u)
    peak = float(np.max(np.abs(lateral))) or 1.0
    drift_sign = 1.0 if params.arc_bias >= 0.0 else -1.0
    lateral = drift_sign * lateral / peak * (params.meander_amp * amp_jit * L)
    lateral += drift_sign * params.meander_drift * L * np.sin(math.pi * u)
    if axis[0] < -20.0 and axis[1] < -20.0 and perp[1] < 0.0:
        perp = -perp
    return lateral[:, None] * perp[None, :]


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def _as_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(path, dtype=float)
    return p[:, :2], p[:, 2]


def _movavg(a: np.ndarray, w: int) -> np.ndarray:
    if w < 2:
        return a.astype(float)
    w = int(w)
    pad = w // 2
    ap = np.pad(a, (pad, pad), mode="edge")
    kern = np.ones(w) / w
    return np.convolve(ap, kern, mode="same")[pad : pad + len(a)]


def velocity_series(path: Path) -> list[float]:
    """Per-step tangential speed (px/s)."""
    xy, t = _as_arrays(path)
    d = np.diff(xy, axis=0)
    dt = np.diff(t)
    dt = np.where(dt > 1e-9, dt, 1e-9)
    return list(np.hypot(d[:, 0], d[:, 1]) / dt)


def peak_velocity_fraction(path: Path) -> float:
    """Fraction of total movement time at which ~50 ms smoothed speed peaks."""
    xy, t = _as_arrays(path)
    d = np.diff(xy, axis=0)
    dt = np.diff(t)
    dt = np.where(dt > 1e-9, dt, 1e-9)
    speed = np.hypot(d[:, 0], d[:, 1]) / dt
    total = t[-1] - t[0]
    if total <= 0:
        return 0.0
    fs = len(speed) / total
    w = max(3, int(round(fs * 0.05)))
    speed = _movavg(speed, w)
    mid = 0.5 * (t[:-1] + t[1:])
    return float((mid[int(np.argmax(speed))] - t[0]) / total)


def count_submovements(path: Path) -> int:
    """Number of ballistic submovements (velocity peaks separated by deep troughs)."""
    xy, t = _as_arrays(path)
    d = np.diff(xy, axis=0)
    dt = np.diff(t)
    dt = np.where(dt > 1e-9, dt, 1e-9)
    speed = np.hypot(d[:, 0], d[:, 1]) / dt
    if len(speed) < 3:
        return 1
    fs = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 125.0
    w = max(3, int(round(fs * 0.10)))
    sm = _movavg(speed, w)
    peak_v = float(sm.max())
    if peak_v <= 0:
        return 1
    thresh = 0.03 * peak_v
    peaks = []
    for i in range(1, len(sm) - 1):
        if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thresh:
            peaks.append(i)
    merged: list[int] = []
    for i in peaks:
        if not merged:
            merged.append(i)
            continue
        j = merged[-1]
        valley = float(sm[j:i].min()) if i > j else sm[i]
        if valley < 0.40 * min(sm[i], sm[j]):
            merged.append(i)
        elif sm[i] > sm[j]:
            merged[-1] = i
    return max(1, len(merged))


def has_corrective_submovement(
    path: Path,
    *,
    dwell_frac: float = 0.17,
    reaccel_ratio: float = 1.7,
    min_reaccel: float = 0.02,
) -> bool:
    """True iff the smoothed speed profile shows a dwell-separated re-acceleration."""
    xy, t = _as_arrays(path)
    d = np.diff(xy, axis=0)
    dt = np.diff(t)
    dt = np.where(dt > 1e-9, dt, 1e-9)
    speed = np.hypot(d[:, 0], d[:, 1]) / dt
    if len(speed) < 5:
        return False
    fs = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 125.0
    w = max(3, int(round(fs * 0.10)))
    sm = _movavg(speed, w)
    peak_v = float(sm.max())
    if peak_v <= 0:
        return False
    running_max = float(sm[0])
    valley = float(sm[0])
    for i in range(1, len(sm)):
        v = float(sm[i])
        if v < valley:
            valley = v
        if (
            running_max >= 0.5 * peak_v
            and valley < dwell_frac * peak_v
            and v > reaccel_ratio * max(valley, 1e-9)
            and v >= min_reaccel * peak_v
        ):
            return True
        if v > running_max:
            running_max = v
            valley = v
    return False


_POWERLAW_SMOOTH_WINDOW = 7


def power_law_beta(path: Path) -> float:
    """Partial regression curvature exponent of the 2/3 power law (expected ~ -1/3)."""
    xy, t = _as_arrays(path)
    xs = _movavg(xy[:, 0], _POWERLAW_SMOOTH_WINDOW)
    ys = _movavg(xy[:, 1], _POWERLAW_SMOOTH_WINDOW)
    sm_xy = np.column_stack([xs, ys])
    d = np.diff(sm_xy, axis=0)
    dt = np.diff(t)
    dt = np.where(dt > 1e-9, dt, 1e-9)
    speed = np.hypot(d[:, 0], d[:, 1]) / dt
    radius = _radius(sm_xy)
    curv_step = 0.5 * (1.0 / radius[:-1] + 1.0 / radius[1:])
    valid = (speed > 1e-3) & (curv_step > 0.0) & (radius[:-1] < _R_MAX * 0.5)
    if valid.sum() < 8:
        return float("nan")
    lv = np.log(speed[valid])
    lc = np.log(curv_step[valid])
    u = np.linspace(0.0, 1.0, len(speed))[valid]
    design = np.column_stack([lc, np.ones_like(u), u, u**2, u**3, u**4])
    coef, *_ = np.linalg.lstsq(design, lv, rcond=None)
    return float(coef[0])


def tremor_bandpower(path: Path, lo: float = 8.0, hi: float = 12.0) -> float:
    """Spectral power of the high-passed positional residual within ``[lo, hi]`` Hz."""
    xy, t = _as_arrays(path)
    if t[-1] <= t[0] or len(t) < 8:
        return 0.0
    fs = (len(t) - 1) / (t[-1] - t[0])
    n = len(t)
    uni_t = np.linspace(t[0], t[-1], n)
    rx = np.interp(uni_t, t, xy[:, 0])
    ry = np.interp(uni_t, t, xy[:, 1])
    w = max(3, int(round(fs / 5.0)))
    resid_x = rx - _movavg(rx, w)
    resid_y = ry - _movavg(ry, w)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= lo) & (freqs <= hi)
    if not np.any(band):
        return 0.0
    px = np.abs(np.fft.rfft(resid_x)) ** 2
    py = np.abs(np.fft.rfft(resid_y)) ** 2
    return float(np.sum(px[band] + py[band]))


def tremor_concentration(path: Path, lo: float = 8.0, hi: float = 12.0) -> float:
    """Spectral concentration of positional residual power in ``[lo, hi]`` Hz vs flat."""
    xy, t = _as_arrays(path)
    if t[-1] <= t[0] or len(t) < 16:
        return 0.0
    fs = (len(t) - 1) / (t[-1] - t[0])
    n = len(t)
    uni_t = np.linspace(t[0], t[-1], n)
    rx = np.interp(uni_t, t, xy[:, 0])
    ry = np.interp(uni_t, t, xy[:, 1])
    w = max(3, int(round(fs / 5.0)))
    rx = rx - _movavg(rx, w)
    ry = ry - _movavg(ry, w)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(rx)) ** 2 + np.abs(np.fft.rfft(ry)) ** 2
    hp = freqs >= 4.0
    band = (freqs >= lo) & (freqs <= hi)
    total = float(psd[hp].sum())
    n_hp = int(hp.sum())
    if total <= 0.0 or n_hp == 0 or band.sum() == 0:
        return 0.0
    in_band_share = float(psd[band].sum()) / total
    flat_share = float(band.sum()) / n_hp
    return in_band_share / flat_share if flat_share > 0.0 else 0.0


def _band_residual(
    path: Path, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Bandpass positional residual to ``[lo, hi]`` Hz on a uniform-time grid."""
    xy, t = _as_arrays(path)
    if t[-1] <= t[0] or len(t) < 32:
        return None
    n = len(t)
    fs = (n - 1) / (t[-1] - t[0])
    uni_t = np.linspace(t[0], t[-1], n)
    rx = np.interp(uni_t, t, xy[:, 0])
    ry = np.interp(uni_t, t, xy[:, 1])
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= lo) & (freqs <= hi)
    if not np.any(band):
        return None

    def _bp(sig: np.ndarray) -> np.ndarray:
        f = np.fft.rfft(sig)
        f2 = np.zeros_like(f)
        f2[band] = f[band]
        return np.fft.irfft(f2, n=n)

    bx, by = _bp(rx), _bp(ry)
    speed = np.hypot(np.gradient(rx), np.gradient(ry)) * fs
    return bx, by, speed, fs


def tremor_speed_coupling(path: Path, lo: float = 8.0, hi: float = 12.0) -> float:
    """Pearson correlation of 8-12 Hz tremor energy with instantaneous speed."""
    res = _band_residual(path, lo, hi)
    if res is None:
        return 0.0
    bx, by, speed, fs = res
    energy = bx**2 + by**2
    w = max(3, int(round(fs * 0.06)))
    e = _movavg(energy, w)
    s = _movavg(speed, w)
    n = len(e)
    trim = max(1, int(round(0.12 * n)))
    if n - 2 * trim < 8:
        return 0.0
    e = e[trim : n - trim]
    s = s[trim : n - trim]
    a = e - e.mean()
    b = s - s.mean()
    sa, sb = float(a.std()), float(b.std())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    return float(np.mean(a * b) / (sa * sb))


def tremor_envelope_nonstationarity(path: Path, lo: float = 8.0, hi: float = 12.0) -> float:
    """Coefficient of variation of the 8-12 Hz tremor amplitude envelope."""
    res = _band_residual(path, lo, hi)
    if res is None:
        return 0.0
    bx, by, _speed, fs = res

    def _env(sig: np.ndarray) -> np.ndarray:
        m = len(sig)
        f = np.fft.fft(sig)
        h = np.zeros(m)
        if m % 2 == 0:
            h[0] = h[m // 2] = 1.0
            h[1 : m // 2] = 2.0
        else:
            h[0] = 1.0
            h[1 : (m + 1) // 2] = 2.0
        return np.abs(np.fft.ifft(f * h))

    env = np.hypot(_env(bx), _env(by))
    w = max(3, int(round(fs * 0.06)))
    env = _movavg(env, w)
    m = float(env.mean())
    return float(env.std() / m) if m > 0.0 else 0.0
