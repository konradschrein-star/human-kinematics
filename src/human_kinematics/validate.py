"""Statistical validation battery comparing kinematic models against biomechanical criteria.

Runs a 7-check timing/entropy self-battery and a 6-check kinematic velocity
battery across simulated streams (keystroke IKI, key dwell, device polling Δt,
and cursor velocity), plus a population-level validation helper
(:func:`validate_population`) and negative-control WindMouse baseline
(:func:`validate_windmouse`).

Timing/entropy checks:
  1. **Spectral slope β** in :data:`SPECTRAL_BAND` (1/f pink spectrum vs white ~0).
  2. **DFA α** in :data:`DFA_BAND` (long-range dependence vs white ~0.5).
  3. **Short-lag ACF persistence** >= :data:`ACF_MIN`.
  4. **Mid-range entropy**: SampEn(m=2, r=0.2*SD) and normalized PermEn(m=4).
  5. **Shuffle-collapse**: shuffling destroys long-range DFA structure.
  6. **Wall-clock cross-stream co-drift** in ``[XCORR_MIN, XCORR_MAX]``.
  7. **No round-millisecond floor spike** (< :data:`FLOOR_SPIKE_MAX`).

Pure ``numpy`` only; SampEn, PermEn, and ApEn are implemented locally.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .keystroke import dwell_series, iki_series, type_plan
from .motor_env import dt_series, to_device_stream
from .noise import autocorr, dfa_alpha, spectral_slope
from .persona import DEFAULT_POPULATION, PersonaParams, persona_params, trait_distance
from .sigma_lognormal import (
    MotorParams,
    generate_path,
    has_corrective_submovement,
    peak_velocity_fraction,
    power_law_beta,
    tremor_bandpower,
    tremor_concentration,
    tremor_envelope_nonstationarity,
    tremor_speed_coupling,
    velocity_series,
)
from .windmouse import wind_mouse_path

__all__ = [
    "SPECTRAL_BAND",
    "DFA_BAND",
    "ACF_MIN",
    "SAMPEN_BAND",
    "PERMEN_BAND",
    "SHUFFLE_MIN_DROP",
    "SHUFFLE_MAX_ALPHA",
    "XCORR_MIN",
    "XCORR_MAX",
    "XCORR_MIN_OVERLAP",
    "FLOOR_SPIKE_MAX",
    "VEL_ASYM_PEAKFRAC_MAX",
    "VEL_ASYM_PEAKFRAC_MIN",
    "VEL_APEN_BAND",
    "VEL_JERK_MAX",
    "VEL_TREMOR_BANDPOWER_MIN",
    "VEL_TREMOR_CONC_MIN",
    "VEL_TREMOR_CONC_MAX",
    "VEL_TREMOR_ENV_NS_MIN",
    "VEL_POWERLAW_BAND",
    "CheckResult",
    "SelfBatteryReport",
    "EngineReport",
    "PopulationValidationReport",
    "sample_entropy",
    "perm_entropy",
    "approximate_entropy",
    "velocity_skew",
    "normalized_jerk",
    "detrended_xcorr",
    "time_aligned_xcorr",
    "round_ms_spike_ratio",
    "run_self_battery",
    "run_velocity_battery",
    "validate_engine",
    "validate_windmouse",
    "validate_population",
    "regenerate_until_pass",
]

# --------------------------------------------------------------------------- #
# Biomechanical acceptance thresholds
# --------------------------------------------------------------------------- #
SPECTRAL_BAND = (0.41, 1.15)
DFA_BAND = (0.63, 1.05)
ACF_MIN = 0.05
SAMPEN_BAND = (0.5, 2.08)
PERMEN_BAND = (0.5, 0.999)
SHUFFLE_MIN_DROP = 0.08
SHUFFLE_MAX_ALPHA = 0.62
XCORR_MIN = 0.05
XCORR_MAX = 0.60
XCORR_MIN_OVERLAP = 16
FLOOR_SPIKE_MAX = 3.0

# Kinematic velocity battery thresholds
VEL_ASYM_PEAKFRAC_MAX = 0.40
VEL_ASYM_PEAKFRAC_MIN = 0.05
VEL_APEN_BAND = (0.20, 1.15)
VEL_JERK_MAX = 18.0
VEL_TREMOR_BANDPOWER_MIN = 1200.0
VEL_TREMOR_CONC_MIN = 1.7
VEL_TREMOR_CONC_MAX = 16.0
VEL_TREMOR_ENV_NS_MIN = 0.95
VEL_POWERLAW_BAND = (-0.90, -0.05)

# Reported for audit only; coalesced browser streams sit below Nyquist for 8-12 Hz.
_VEL_SKIP_OVERALL = frozenset({"velocity_tremor"})

_ACF_LAGS = 10
_N_SHUFFLE = 5
_DT_WINDOW = 1024


# --------------------------------------------------------------------------- #
# Report types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CheckResult:
    """One validation check result (``passed=None`` when skipped)."""

    name: str
    value: float | None
    passed: bool | None
    lo: float | None = None
    hi: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class SelfBatteryReport:
    """Structured result of the 7-check timing battery or 6-check kinematic battery."""

    kind: str
    n: int
    checks: tuple[CheckResult, ...]
    overall_pass: bool

    def get(self, name: str) -> CheckResult:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)

    def passed(self, name: str) -> bool | None:
        return self.get(name).passed

    def failing(self) -> list[str]:
        return [c.name for c in self.checks if c.passed is False]

    def passing(self) -> list[str]:
        return [c.name for c in self.checks if c.passed is True]


# --------------------------------------------------------------------------- #
# Entropy estimators (pure numpy)
# --------------------------------------------------------------------------- #
def sample_entropy(series: list[float], m: int = 2, r_factor: float = 0.2) -> float:
    """Sample entropy ``SampEn(m, r = r_factor * SD)`` (Richman & Moorman 2000)."""
    x = np.asarray(series, dtype=float)
    n = x.size
    if n < m + 2:
        raise ValueError("sample_entropy needs at least m+2 samples")
    sd = float(np.std(x))
    if sd == 0.0:
        return 0.0
    r = r_factor * sd

    def _count(mm: int) -> int:
        vectors = np.array([x[i : i + mm] for i in range(n - mm + 1)])
        dist = np.max(np.abs(vectors[:, None, :] - vectors[None, :, :]), axis=2)
        return int(np.count_nonzero(dist <= r)) - len(vectors)

    b = _count(m)
    a = _count(m + 1)
    if b == 0:
        raise ValueError("no length-m matches; series too short or r too small")
    if a == 0:
        return math.inf
    return float(-math.log(a / b))


def perm_entropy(series: list[float], m: int = 4) -> float:
    """Normalized permutation entropy of order ``m`` (Bandt & Pompe 2002)."""
    x = np.asarray(series, dtype=float)
    n = x.size
    if n < m + 1:
        raise ValueError("perm_entropy needs at least m+1 samples")
    counts: dict[tuple[int, ...], int] = {}
    for i in range(n - m + 1):
        pattern = tuple(int(v) for v in np.argsort(x[i : i + m], kind="stable"))
        counts[pattern] = counts.get(pattern, 0) + 1
    total = sum(counts.values())
    entropy = 0.0
    for c in counts.values():
        p = c / total
        entropy -= p * math.log(p)
    return float(entropy / math.log(math.factorial(m)))


def approximate_entropy(series: list[float], m: int = 2, r_factor: float = 0.2) -> float:
    """Approximate entropy ``ApEn(m, r = r_factor * SD)`` (Pincus 1991)."""
    x = np.asarray(series, dtype=float)
    n = x.size
    if n < m + 2:
        raise ValueError("approximate_entropy needs at least m+2 samples")
    sd = float(np.std(x))
    if sd == 0.0:
        return 0.0
    r = r_factor * sd

    def _phi(mm: int) -> float:
        vectors = np.array([x[i : i + mm] for i in range(n - mm + 1)])
        dist = np.max(np.abs(vectors[:, None, :] - vectors[None, :, :]), axis=2)
        counts = np.count_nonzero(dist <= r, axis=1)
        return float(np.mean(np.log(counts / len(vectors))))

    return float(_phi(m) - _phi(m + 1))


# --------------------------------------------------------------------------- #
# Velocity kinematic helpers
# --------------------------------------------------------------------------- #
def velocity_skew(vel: list[float]) -> float:
    """Fisher skewness of tangential speed samples."""
    v = np.asarray(vel, dtype=float)
    if v.size < 3:
        return 0.0
    sd = float(v.std())
    if sd == 0.0:
        return 0.0
    return float(np.mean(((v - v.mean()) / sd) ** 3))


def normalized_jerk(path: list[tuple[float, float, float]]) -> float:
    """Log dimensionless jerk of a cursor trajectory (smaller = smoother)."""
    arr = np.asarray(path, dtype=float)
    xy, t = arr[:, :2], arr[:, 2]
    if t[-1] <= t[0] or len(t) < 8:
        return 0.0
    n = len(t)
    dur = float(t[-1] - t[0])
    uni_t = np.linspace(t[0], t[-1], n)
    dt = dur / (n - 1)
    rx = np.interp(uni_t, t, xy[:, 0])
    ry = np.interp(uni_t, t, xy[:, 1])
    vx, vy = np.gradient(rx, dt), np.gradient(ry, dt)
    ax, ay = np.gradient(vx, dt), np.gradient(vy, dt)
    jx, jy = np.gradient(ax, dt), np.gradient(ay, dt)
    peak_speed = float(np.max(np.hypot(vx, vy)))
    if peak_speed <= 1e-9:
        return 0.0
    mean_jerk_sq = float(np.mean(jx**2 + jy**2))
    dj = (dur**3 / peak_speed**2) * mean_jerk_sq
    return float(np.log(dj)) if dj > 0 else 0.0


# --------------------------------------------------------------------------- #
# Cross-stream and quantization helpers
# --------------------------------------------------------------------------- #
def detrended_xcorr(a: list[float], b: list[float]) -> float:
    """Zero-lag Pearson correlation of two linearly detrended streams."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    n = min(x.size, y.size)
    if n < 4:
        return 0.0
    x = x[:n]
    y = y[:n]
    t = np.arange(n, dtype=float)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    sx, sy = float(x.std()), float(y.std())
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return float(np.mean(x * y) / (sx * sy))


def time_aligned_xcorr(
    a: list[float],
    a_times: list[float],
    b: list[float],
    b_times: list[float],
    *,
    min_overlap: int = XCORR_MIN_OVERLAP,
) -> float | None:
    """Detrended cross-correlation of two streams resampled onto their shared
    wall-clock overlap window; returns ``None`` if overlap is insufficient."""
    av = np.asarray(a, dtype=float)
    at = np.asarray(a_times, dtype=float)
    bv = np.asarray(b, dtype=float)
    bt = np.asarray(b_times, dtype=float)
    if av.size < 2 or bv.size < 2 or at.size != av.size or bt.size != bv.size:
        return None
    lo = max(float(at.min()), float(bt.min()))
    hi = min(float(at.max()), float(bt.max()))
    if hi <= lo:
        return None
    na = int(np.count_nonzero((at >= lo) & (at <= hi)))
    nb = int(np.count_nonzero((bt >= lo) & (bt <= hi)))
    if min(na, nb) < int(min_overlap):
        return None
    m = max(na, nb)
    grid = np.linspace(lo, hi, m)
    ai = np.interp(grid, at, av)
    bi = np.interp(grid, bt, bv)
    t = np.arange(m, dtype=float)
    ai = ai - np.polyval(np.polyfit(t, ai, 1), t)
    bi = bi - np.polyval(np.polyfit(t, bi, 1), t)
    sa, sb = float(ai.std()), float(bi.std())
    if sa == 0.0 or sb == 0.0:
        return 0.0
    return float(np.mean(ai * bi) / (sa * sb))


def round_ms_spike_ratio(series_ms: list[float]) -> float:
    """Excess histogram density at integer-millisecond boundaries vs uniform."""
    v = np.asarray(series_ms, dtype=float)
    if v.size == 0:
        return 0.0
    frac = v - np.floor(v)
    nbins = 20
    hist, _ = np.histogram(frac, bins=nbins, range=(0.0, 1.0))
    expected = v.size / nbins
    if expected == 0:
        return 0.0
    return float(hist[0] / expected)


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def _check_spectral_slope(series: list[float]) -> CheckResult:
    beta = spectral_slope(series)
    lo, hi = SPECTRAL_BAND
    return CheckResult("spectral_slope", beta, lo <= beta <= hi, lo, hi,
                       "1/f spectral exponent of the interval series (white ~ 0)")


def _check_dfa_alpha(series: list[float]) -> CheckResult:
    alpha = dfa_alpha(series)
    lo, hi = DFA_BAND
    return CheckResult("dfa_alpha", alpha, lo <= alpha <= hi, lo, hi,
                       "DFA long-range correlation exponent (white ~ 0.5)")


def _check_acf(series: list[float]) -> CheckResult:
    lags = min(_ACF_LAGS, len(series) - 1)
    acf1 = autocorr(series, 1)
    acf_short = float(np.mean([autocorr(series, k) for k in range(1, lags + 1)]))
    return CheckResult("acf_sign", acf_short, acf_short >= ACF_MIN, ACF_MIN, None,
                       f"mean ACF lags 1..{lags}; lag-1={acf1:+.3f} (white ~ 0)")


def _check_entropy(series: list[float]) -> CheckResult:
    se = sample_entropy(series, m=2, r_factor=0.2)
    pe = perm_entropy(series, m=4)
    se_lo, se_hi = SAMPEN_BAND
    pe_lo, pe_hi = PERMEN_BAND
    ok = (se_lo <= se <= se_hi) and (pe_lo <= pe <= pe_hi)
    return CheckResult("entropy_midrange", se, ok, se_lo, se_hi,
                       f"SampEn(2,0.2SD)={se:.3f} in [{se_lo},{se_hi}]; "
                       f"PermEn(4)={pe:.4f} in [{pe_lo},{pe_hi}]")


def _check_shuffle_collapse(series: list[float], *, seed: int) -> CheckResult:
    alpha0 = dfa_alpha(series)
    x = np.asarray(series, dtype=float)
    shuffled_alphas = []
    for k in range(_N_SHUFFLE):
        rng = np.random.default_rng(seed + k)
        s = x.copy()
        rng.shuffle(s)
        shuffled_alphas.append(dfa_alpha(list(s)))
    alpha_shuf = float(np.mean(shuffled_alphas))
    drop = alpha0 - alpha_shuf
    ok = (drop >= SHUFFLE_MIN_DROP) and (alpha_shuf <= SHUFFLE_MAX_ALPHA)
    return CheckResult("shuffle_collapse", drop, ok, SHUFFLE_MIN_DROP, None,
                       f"DFA alpha {alpha0:.3f} -> {alpha_shuf:.3f} on shuffle "
                       f"(drop {drop:+.3f})")


def _check_cross_stream(
    series: list[float],
    times: list[float] | None,
    aux: list[float] | None,
    aux_times: list[float] | None,
) -> CheckResult:
    if aux is None:
        return CheckResult("cross_channel", None, None, XCORR_MIN, None,
                           "skipped (no auxiliary stream)")
    if times is None or aux_times is None:
        n = min(len(series), len(aux))
        idx = list(range(n))
        r = time_aligned_xcorr(series[:n], idx, aux[:n], idx)
    else:
        r = time_aligned_xcorr(series, times, aux, aux_times)
    if r is None:
        return CheckResult("cross_channel", None, None, XCORR_MIN, XCORR_MAX,
                           "N/A — streams do not overlap in wall-clock time")
    ok = XCORR_MIN <= abs(r) <= XCORR_MAX
    return CheckResult("cross_channel", r, ok, XCORR_MIN, XCORR_MAX,
                       f"wall-clock detrended cross-correlation in [{XCORR_MIN}, {XCORR_MAX}]")


def _check_floor_spike(series: list[float]) -> CheckResult:
    ratio = round_ms_spike_ratio(series)
    return CheckResult("ks_no_floor_spike", ratio, ratio < FLOOR_SPIKE_MAX,
                       None, FLOOR_SPIKE_MAX,
                       "integer-ms boundary density / uniform")


def _check_velocity_asymmetry(path: list[tuple[float, float, float]]) -> CheckResult:
    frac = peak_velocity_fraction(path)
    ok = VEL_ASYM_PEAKFRAC_MIN <= frac <= VEL_ASYM_PEAKFRAC_MAX
    return CheckResult("velocity_asymmetry", frac, ok,
                       VEL_ASYM_PEAKFRAC_MIN, VEL_ASYM_PEAKFRAC_MAX,
                       "ballistic early speed peak (rise < decay)")


def _check_velocity_apen(vel: list[float]) -> CheckResult:
    a = approximate_entropy(vel, m=2, r_factor=0.2)
    lo, hi = VEL_APEN_BAND
    return CheckResult("velocity_apen", a, lo <= a <= hi, lo, hi,
                       "ApEn(2,0.2SD) mid-range complexity")


def _check_velocity_jerk(path: list[tuple[float, float, float]]) -> CheckResult:
    j = normalized_jerk(path)
    return CheckResult("velocity_jerk", j, j <= VEL_JERK_MAX, None, VEL_JERK_MAX,
                       "log dimensionless jerk smoothness bound")


def _check_velocity_neuromotor(path: list[tuple[float, float, float]]) -> CheckResult:
    has_corr = has_corrective_submovement(path, dwell_frac=0.10, reaccel_ratio=2.5)
    conc = tremor_concentration(path)
    ens = tremor_envelope_nonstationarity(path)
    sc = tremor_speed_coupling(path)
    return CheckResult(
        "velocity_neuromotor",
        1.0 if has_corr else 0.0,
        has_corr,
        None,
        None,
        f"deep-dwell corrective_submovement={has_corr}; tremor audit "
        f"[envelope_ns={ens:.3f}, conc={conc:.2f}, speed_coupling={sc:+.3f}]",
    )


def _check_velocity_tremor(path: list[tuple[float, float, float]]) -> CheckResult:
    bp = tremor_bandpower(path)
    return CheckResult("velocity_tremor", bp, bp >= VEL_TREMOR_BANDPOWER_MIN,
                       VEL_TREMOR_BANDPOWER_MIN, None,
                       "8-12 Hz positional-residual tremor power (audit)")


def _check_velocity_powerlaw(path: list[tuple[float, float, float]]) -> CheckResult:
    b = power_law_beta(path)
    lo, hi = VEL_POWERLAW_BAND
    ok = math.isfinite(b) and (lo <= b <= hi)
    return CheckResult("velocity_powerlaw", b if math.isfinite(b) else None, ok, lo, hi,
                       "2/3 power-law curvature exponent (~ -1/3)")


# --------------------------------------------------------------------------- #
# Batteries
# --------------------------------------------------------------------------- #
def run_self_battery(
    series: list[float],
    *,
    kind: str,
    aux_channel: list[float] | None = None,
    times: list[float] | None = None,
    aux_times: list[float] | None = None,
    shuffle_seed: int = 0,
    skip_overall: frozenset[str] = frozenset(),
) -> SelfBatteryReport:
    """Run the 7-check timing & 1/f self-battery on ``series``."""
    checks = (
        _check_spectral_slope(series),
        _check_dfa_alpha(series),
        _check_acf(series),
        _check_entropy(series),
        _check_shuffle_collapse(series, seed=shuffle_seed),
        _check_cross_stream(series, times, aux_channel, aux_times),
        _check_floor_spike(series),
    )
    overall = all(
        c.passed for c in checks
        if c.passed is not None and c.name not in skip_overall
    )
    return SelfBatteryReport(kind=kind, n=len(series), checks=checks, overall_pass=overall)


def run_velocity_battery(
    path: list[tuple[float, float, float]],
    *,
    kind: str = "velocity",
    session_path: list[tuple[float, float, float]] | None = None,
) -> SelfBatteryReport:
    """Run the 6-check kinematic velocity battery on a cursor trajectory."""
    vel = velocity_series(path)
    neuromotor_path = session_path if session_path is not None else path
    checks = (
        _check_velocity_asymmetry(path),
        _check_velocity_apen(vel),
        _check_velocity_jerk(path),
        _check_velocity_neuromotor(neuromotor_path),
        _check_velocity_tremor(path),
        _check_velocity_powerlaw(path),
    )
    overall = all(
        c.passed for c in checks
        if c.passed is not None and c.name not in _VEL_SKIP_OVERALL
    )
    return SelfBatteryReport(kind=kind, n=len(vel), checks=checks, overall_pass=overall)


@dataclass(frozen=True)
class EngineReport:
    """Multi-stream validation report for one ``(subject, seed)`` simulation."""

    persona: str
    seed: int
    iki: SelfBatteryReport
    dwell: SelfBatteryReport
    dt: SelfBatteryReport
    velocity: SelfBatteryReport
    iki_beta: float

    @property
    def overall_pass(self) -> bool:
        return all(
            r.overall_pass for r in (self.iki, self.dwell, self.dt, self.velocity)
        )

    def channel(self, name: str) -> SelfBatteryReport:
        return {
            "iki": self.iki,
            "dwell": self.dwell,
            "dt": self.dt,
            "velocity": self.velocity,
        }[name]


@dataclass(frozen=True)
class PopulationValidationReport:
    """Cohort-level validation summary across multiple simulated subjects."""

    persona_ids: tuple[str, ...]
    reports: tuple[EngineReport, ...]
    pass_rate: float
    min_trait_distance: float
    mean_iki_beta: float
    mean_iki_dfa: float
    windmouse_failed: bool


# --------------------------------------------------------------------------- #
# Engine vs WindMouse convenience validators
# --------------------------------------------------------------------------- #
_VALIDATION_TEXT = (
    "the quick brown fox jumps over the lazy dog while a jovial wizard "
    "brews toxic mead for the very evil queen and jack. pack my box with "
    "five dozen liquor jugs and quickly ship them all next day. "
) * 4

_SESSION_LEGS = 6
_SESSION_LEG_AMPLITUDES = (250.0, 550.0, 900.0, 400.0, 1300.0, 700.0)
_SESSION_LEG_TURNS = (0.6, -1.1, 2.0, -0.4, 1.4, -2.3)


def _session_targets(start: tuple[float, float]) -> list[tuple[float, float]]:
    """Deterministic multi-reach waypoint skeleton relative to ``start``."""
    x, y = start
    heading = 0.3
    out: list[tuple[float, float]] = []
    for amp, turn in zip(_SESSION_LEG_AMPLITUDES, _SESSION_LEG_TURNS, strict=True):
        heading += turn
        x = x + amp * math.cos(heading)
        y = y + amp * math.sin(heading)
        out.append((x, y))
    return out


def _sequential_session_path(
    start: tuple[float, float],
    targets: list[tuple[float, float]],
    *,
    motor: MotorParams,
    seed: int,
) -> list[tuple[float, float, float]]:
    """Concatenate sequential point-to-point reaches into one continuous session."""
    leg_seeds = np.random.default_rng(seed).integers(0, 2**62, size=len(targets))
    cur = start
    t_offset = 0.0
    session: list[tuple[float, float, float]] = []
    for leg_seed, target in zip(leg_seeds, targets, strict=True):
        leg = generate_path(cur[0], cur[1], target[0], target[1], params=motor, seed=int(leg_seed))
        pts = [(x, y, t + t_offset) for x, y, t in leg]
        if session:
            pts = pts[1:]
        session.extend(pts)
        t_offset = session[-1][2]
        cur = target
    return session


def _persona_motor(params: PersonaParams) -> MotorParams:
    """Project a 22-trait :class:`PersonaParams` onto :class:`MotorParams`."""
    persona_seed = int.from_bytes(
        hashlib.sha256(repr(params).encode("utf-8")).digest()[:8], "big"
    ) & ((1 << 63) - 1)
    return MotorParams(
        persona_seed=persona_seed,
        peak_velocity=params.peak_velocity_mean,
        tau=max(0.15, min(0.45, params.movement_time_tau)),
        fitts_a=params.fitts_a,
        fitts_b=params.fitts_b,
        submovement_rate=params.submovement_rate,
        undershoot_lo=max(0.6, min(0.95, params.undershoot_ratio - 0.03)),
        undershoot_hi=max(0.7, min(0.99, params.undershoot_ratio + 0.03)),
        overshoot_rate=max(0.0, min(1.0, params.overshoot_rate)),
        arc_bias=max(-0.12, min(0.12, params.arc_bias * 0.12)),
        tremor_amp=params.tremor_amp,
        tremor_lo=max(1.0, params.tremor_freq - 1.5),
        tremor_hi=params.tremor_freq + 1.5,
        alpha_target=params.alpha_target,
        terminal_dwell=True,
    )


def validate_engine(persona: str, seed: int) -> EngineReport:
    """Generate all four engine streams (IKI, dwell, device Δt, velocity) and
    run the full biomechanical validation battery."""
    params = persona_params(persona)
    motor = _persona_motor(params)

    targets = _session_targets((0.0, 0.0))
    dt_path = _sequential_session_path((0.0, 0.0), targets, motor=motor, seed=seed)
    vel_path = generate_path(0.0, 0.0, 1300.0, 850.0, params=motor, seed=seed)
    stream = to_device_stream(dt_path, params=params, seed=seed, observe=False)
    dt_ms = [d * 1000.0 for d in dt_series(stream)][:_DT_WINDOW]

    plan = type_plan(_VALIDATION_TEXT, params=params, seed=seed)
    iki = iki_series(plan)
    dwell = dwell_series(plan)
    key_down = [e.down_t for e in plan]

    r_iki = run_self_battery(
        iki, kind="iki",
        aux_channel=dwell, times=key_down[1:], aux_times=key_down,
        shuffle_seed=seed,
    )
    r_dwell = run_self_battery(
        dwell, kind="dwell", shuffle_seed=seed,
        skip_overall=frozenset({"spectral_slope"}),
    )
    r_dt = run_self_battery(dt_ms, kind="dt", shuffle_seed=seed)
    r_vel = run_velocity_battery(vel_path, session_path=dt_path)

    iki_beta_val = r_iki.get("spectral_slope").value
    return EngineReport(
        persona=persona,
        seed=seed,
        iki=r_iki,
        dwell=r_dwell,
        dt=r_dt,
        velocity=r_vel,
        iki_beta=float(iki_beta_val) if iki_beta_val is not None else 0.0,
    )


def regenerate_until_pass(
    persona: str,
    seed: int,
    *,
    max_attempts: int = 32,
    seed_step: int = 1,
) -> EngineReport:
    """Advance ``seed`` deterministically until all four validation batteries pass."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    s = int(seed)
    for _ in range(int(max_attempts)):
        report = validate_engine(persona, s)
        if report.overall_pass:
            return report
        s += int(seed_step)
    raise RuntimeError(
        f"regenerate_until_pass: no passing seed for subject {persona!r} within "
        f"{max_attempts} attempts from seed {seed} (step {seed_step})"
    )


def validate_windmouse(seed: int) -> SelfBatteryReport:
    """Run the battery on the negative-control WindMouse baseline (expected FAIL)."""
    rng = np.random.default_rng(seed)
    wm = wind_mouse_path(0, 0, 1300, 850, seed=seed)
    n = max(len(wm) - 1, 600)
    white_ms = list(np.round(rng.uniform(6.0, 22.0, size=n)))
    arr = np.asarray(wm, dtype=float)
    velocity = list(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])))
    return run_self_battery(
        white_ms, kind="windmouse_timing", aux_channel=velocity, shuffle_seed=seed
    )


def validate_population(
    persona_ids: Sequence[str] | None = None,
    *,
    seed: int = 42,
) -> PopulationValidationReport:
    """Validate a cohort of subjects and verify non-linkability + WindMouse contrast."""
    ids = tuple(persona_ids) if persona_ids is not None else tuple(
        f"subject-{i:02d}" for i in range(6)
    )
    reports = tuple(
        validate_engine(pid, seed + i * 17) for i, pid in enumerate(ids)
    )
    people = [persona_params(pid) for pid in ids]
    min_dist = math.inf
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            min_dist = min(
                min_dist, trait_distance(people[i], people[j], population=DEFAULT_POPULATION)
            )
    if not math.isfinite(min_dist):
        min_dist = 0.0
    pass_rate = sum(1 for r in reports if r.overall_pass) / max(1, len(reports))
    mean_beta = float(np.mean([r.iki_beta for r in reports])) if reports else 0.0
    dfa_vals = [
        float(r.iki.get("dfa_alpha").value)
        for r in reports
        if r.iki.get("dfa_alpha").value is not None
    ]
    mean_dfa = float(np.mean(dfa_vals)) if dfa_vals else 0.0
    wm_rep = validate_windmouse(seed)
    return PopulationValidationReport(
        persona_ids=ids,
        reports=reports,
        pass_rate=pass_rate,
        min_trait_distance=float(min_dist),
        mean_iki_beta=mean_beta,
        mean_iki_dfa=mean_dfa,
        windmouse_failed=not wm_rep.overall_pass,
    )
