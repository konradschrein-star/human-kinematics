"""Per-subject behavioral parameterization (22-trait population prior & seed model).

Two levels:

* ``theta_p = persona_params(id)`` — a **stable** trait vector (the subject's
  behavioral parameterization), sampled once from a corpus-fitted population
  prior. Same id -> same ``theta_p`` across runs and processes; different ids ->
  different ``theta_p``. :func:`fleet_personas` additionally enforces a minimum
  pairwise trait distance so simulated subjects do not cluster in trait space.

* ``seed = action_seed(persona, run, action)`` — a fresh deterministic seed per
  ``(subject, run, action)`` triple. The downstream generator ``g(theta_p, seed)``
  produces a fresh realization each run (fresh colored noise + fresh ``s(t)``):
  same subject -> same distribution, different run -> different trajectory.

Cross-process stability comes from :mod:`hashlib` (SHA-256), never Python's
salted builtin ``hash()``.

Every trait is drawn uniformly from a documented HCI population range anchored
to pointing kinematics (Card, English & Burr 1978; MacKenzie 1992; Fitts 1954),
1/f timing dynamics (Gilden 2001), and keystroke dynamics (Dhakal et al. 2018).
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, fields, replace
from itertools import pairwise

__all__ = [
    "Population",
    "DEFAULT_POPULATION",
    "LEGACY_FIXED_PERSONA_IDS",
    "PersonaParams",
    "DEFAULT_SPEED_TIER",
    "SpeedEnvelopeError",
    "SPEED_DIAL_MIN",
    "SPEED_DIAL_MAX",
    "SPEED_DIAL_DEFAULT",
    "SPEED_DIAL_MULTIPLIER_RANGE",
    "TYPING_NEUTRAL_MULTIPLIER",
    "TYPING_DIAL_DEFAULT_MULTIPLIER",
    "TYPING_FAST_HUMAN_IKI_MS",
    "TYPING_DIAL_MULTIPLIER_RANGE",
    "persona_params",
    "trait_distance",
    "fleet_personas",
    "action_seed",
    "resolve_speed_tier",
    "dial_to_multiplier",
    "typing_dial_to_multiplier",
    "typing_multiplier_to_dial",
    "multiplier_to_dial",
    "apply_speed",
    "apply_typing_speed",
]

# ---------------------------------------------------------------------------
# Population prior: ordered (trait -> [lo, hi]) ranges.
# ---------------------------------------------------------------------------
# Order is load-bearing: PersonaParams fields, sampling, and trait_distance all
# iterate this mapping. Keep the two in sync.

_TRAIT_RANGES: dict[str, tuple[float, float]] = {
    # --- Mouse kinematics (Card, English & Burr 1978; MacKenzie 1992; Fitts 1954) ---
    "fitts_a": (0.035, 0.085),              # s     — Fitts intercept MT = a + b*log2(A/W+1)
    "fitts_b": (0.026, 0.046),              # s/bit — Fitts slope (multi-submovement ~0.18-0.21 s/bit)
    "peak_velocity_mean": (2200.0, 4200.0), # px/s  — human desktop ballistic velocity
    "movement_time_tau": (0.15, 0.45),      # s     — lognormal stroke peak-time fraction prior
    "submovement_rate": (0.15, 0.30),       # k in Poisson(rate*ID) corrective submovements
    "undershoot_ratio": (0.85, 0.95),       # primary submovement undershoots to 85-95% of A
    "overshoot_rate": (0.0, 0.30),          # prob. of a terminal overshoot correction
    "arc_bias": (-1.0, 1.0),                # signed curvature / handedness arc bias
    "tremor_amp": (0.3, 1.5),               # px    — physiological tremor amplitude
    "tremor_freq": (8.0, 12.0),             # Hz    — physiological tremor frequency (~10 +/- 2)
    # --- Motor environment ---
    "dpi": (400.0, 3200.0),                 # mouse sensor DPI
    "pointer_speed": (0.4, 1.6),            # OS pointer acceleration linear speed multiplier
    # --- Keystroke dynamics (Dhakal et al. 2018; CMU DSL calibration) ---
    "dwell_mean": (72.0, 118.0),            # ms    — key hold mean (centered ~95 ms)
    "dwell_sd": (12.0, 32.0),               # ms    — key hold SD (corpus anchor ~22 ms)
    "iki_base": (104.0, 480.0),             # ms    — base inter-key interval ~12000/WPM
    "error_rate": (0.01, 0.07),             # base typing error rate (~0.04, scaled by 1-skill)
    # --- Timing / 1-f serial structure ---
    "alpha_target": (0.75, 1.0),            # target DFA alpha (1/f pink-noise long-memory)
    # --- Scroll fling constants ---
    "scroll_fling_fraction": (0.5, 0.9),    # fling chunk as fraction of viewport
    "scroll_peak_velocity": (900.0, 2600.0),# px/s  — fling peak velocity
    "scroll_decay_tau": (205.0, 445.0),     # ms    — fling decay time constant
    # --- Behavioral-mode bias ---
    "watch_fraction_bias": (0.0, 1.0),      # dwell-fraction Beta-mixture bias
    # --- Overall skill ---
    "skill": (0.0, 1.0),                    # skill in [0,1]; modulates rollover / error / speed
}


@dataclass(frozen=True)
class Population:
    """A named population prior: per-trait ``[lo, hi]`` uniform ranges."""

    name: str
    version: str
    ranges: dict[str, tuple[float, float]]


DEFAULT_POPULATION = Population(
    name="human-input-master",
    version="v1",
    ranges=dict(_TRAIT_RANGES),
)


@dataclass(frozen=True)
class PersonaParams:
    """A subject's stable 22-trait vector ``theta_p``.

    Fields mirror :data:`DEFAULT_POPULATION.ranges` one-to-one and in order.
    """

    # Mouse kinematics
    fitts_a: float
    fitts_b: float
    peak_velocity_mean: float
    movement_time_tau: float
    submovement_rate: float
    undershoot_ratio: float
    overshoot_rate: float
    arc_bias: float
    tremor_amp: float
    tremor_freq: float
    # Motor environment
    dpi: float
    pointer_speed: float
    # Keystroke dynamics
    dwell_mean: float
    dwell_sd: float
    iki_base: float
    error_rate: float
    # Timing / 1-f
    alpha_target: float
    # Scroll
    scroll_fling_fraction: float
    scroll_peak_velocity: float
    scroll_decay_tau: float
    # Behavioral
    watch_fraction_bias: float
    # Skill
    skill: float


# ---------------------------------------------------------------------------
# Deterministic hashing (cross-process stable; NOT builtin hash()).
# ---------------------------------------------------------------------------

_SEP = "\x1f"  # ASCII unit separator; avoids delimiter collisions.


def _digest_int(*parts: str, nbytes: int = 8) -> int:
    """Stable big-endian int from the SHA-256 of separator-joined parts."""
    data = _SEP.join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:nbytes], "big")


def _sample(persona_id: str, population: Population, attempt: int) -> PersonaParams:
    """Deterministically sample ``theta_p`` for ``(persona_id, attempt)``.

    ``attempt`` folds into the seed so :func:`fleet_personas` can draw an
    alternate (still deterministic) realization on a collision without changing
    the subject id.
    """
    seed = _digest_int(population.name, population.version, persona_id, str(attempt))
    rng = random.Random(seed)
    values = {name: rng.uniform(lo, hi) for name, (lo, hi) in population.ranges.items()}
    return PersonaParams(**values)


#: Legacy subject ids that :func:`persona_params` answers with a hard-coded
#: vector regardless of the population prior (historical v5/v6 negative
#: controls). Every subject given one of these ids would share an identical
#: behavioral fingerprint, so ``version_spec.resolve_persona`` rejects them.
_LEGACY_V5_IDS: tuple[str, ...] = ("v5", "v5-organic")
_LEGACY_V6_IDS: tuple[str, ...] = ("v6", "v6-multidevice", "v6-cognitive", "v6-organic")
LEGACY_FIXED_PERSONA_IDS: frozenset[str] = frozenset(_LEGACY_V5_IDS + _LEGACY_V6_IDS)


def persona_params(
    persona_id: str, *, population: Population = DEFAULT_POPULATION
) -> PersonaParams:
    """Map a subject id to its stable 22-trait vector ``theta_p``.

    Same id -> same ``theta_p`` across calls, runs, and processes; different
    ids -> different ``theta_p``. The ids in :data:`LEGACY_FIXED_PERSONA_IDS`
    return historical fixed vectors and ignore ``population``.
    """
    if persona_id in _LEGACY_V6_IDS:
        return PersonaParams(
            fitts_a=0.070,
            fitts_b=0.040,
            peak_velocity_mean=1350.0,
            movement_time_tau=0.34,
            submovement_rate=0.16,
            undershoot_ratio=0.92,
            overshoot_rate=0.05,
            arc_bias=0.07,
            tremor_amp=0.45,
            tremor_freq=10.2,
            dpi=1000.0,
            pointer_speed=1.0,
            dwell_mean=80.0,
            dwell_sd=16.0,
            iki_base=175.0,
            error_rate=0.02,
            alpha_target=0.90,
            scroll_fling_fraction=0.35,
            scroll_peak_velocity=820.0,
            scroll_decay_tau=0.28,
            watch_fraction_bias=0.0,
            skill=0.82,
        )
    if persona_id in _LEGACY_V5_IDS:
        return PersonaParams(
            fitts_a=0.075,
            fitts_b=0.042,
            peak_velocity_mean=1400.0,
            movement_time_tau=0.35,
            submovement_rate=0.18,
            undershoot_ratio=0.92,
            overshoot_rate=0.06,
            arc_bias=0.08,
            tremor_amp=0.5,
            tremor_freq=9.8,
            dpi=1000.0,
            pointer_speed=1.0,
            dwell_mean=82.0,
            dwell_sd=18.0,
            iki_base=180.0,
            error_rate=0.02,
            alpha_target=0.88,
            scroll_fling_fraction=0.35,
            scroll_peak_velocity=800.0,
            scroll_decay_tau=0.28,
            watch_fraction_bias=0.0,
            skill=0.80,
        )
    return _sample(persona_id, population, 0)


def trait_distance(
    a: PersonaParams, b: PersonaParams, *, population: Population = DEFAULT_POPULATION
) -> float:
    """Normalized Euclidean distance between two subjects in 22-trait space.

    Each trait is min-max normalized to ``[0, 1]`` using the population ranges,
    then the Euclidean distance is divided by ``sqrt(n_traits)`` so the result
    lands in ``[0, 1]`` (0 = identical, ~1 = opposite corners).
    """
    ranges = population.ranges
    acc = 0.0
    for name, (lo, hi) in ranges.items():
        span = hi - lo
        if span == 0:
            continue
        na = (getattr(a, name) - lo) / span
        nb = (getattr(b, name) - lo) / span
        acc += (na - nb) ** 2
    return (acc**0.5) / (len(ranges) ** 0.5)


def fleet_personas(
    ids: list[str],
    *,
    min_distance: float,
    population: Population = DEFAULT_POPULATION,
    max_attempts: int = 2000,
) -> list[PersonaParams]:
    """Return a cohort of subjects with an enforced minimum pairwise trait distance.

    Greedily accepts each id at its canonical realization (attempt 0). On a
    collision (distance < ``min_distance`` to any accepted subject), it draws
    successive deterministic alternates (attempt 1, 2, ...) until one clears all
    accepted subjects. Raises :class:`ValueError` if no realization can satisfy
    ``min_distance`` within ``max_attempts``.
    """
    accepted: list[PersonaParams] = []
    for persona_id in ids:
        placed: PersonaParams | None = None
        for attempt in range(max_attempts):
            candidate = _sample(persona_id, population, attempt)
            if all(
                trait_distance(candidate, other, population=population) >= min_distance
                for other in accepted
            ):
                placed = candidate
                break
        if placed is None:
            raise ValueError(
                f"cannot place subject {persona_id!r} at min_distance={min_distance} "
                f"within {max_attempts} attempts (min_distance likely infeasible)"
            )
        accepted.append(placed)
    return accepted


def action_seed(persona_id: str, run_id: str, action: str) -> int:
    """Stable per-(subject, run, action) seed for a simulation realization.

    Deterministic and cross-process stable (SHA-256). Returned as a
    non-negative 63-bit int suitable for ``random.Random`` / numpy seeding.
    """
    return _digest_int(persona_id, run_id, action) & ((1 << 63) - 1)


# ---------------------------------------------------------------------------
# Speed envelope: shift velocity/timing traits while preserving trajectory shape.
# Every scaled trait is clamped back into ``population.ranges`` (human envelope).
# Out-of-bounds multiplier/tier requests raise ``SpeedEnvelopeError`` loudly.
# ---------------------------------------------------------------------------

_SPEED_TIERS: dict[str, float] = {
    "natural": 0.80,    # relaxed desktop pacing (~500-750 px/s, peak <= 1600 px/s)
    "calibrated": 1.0,  # unmodified corpus-fit prior
    "skilled": 1.35,    # default skilled desktop operator pace (envelope-clamped)
    "fast": 1.6,        # upper end of the physiological envelope
}

DEFAULT_SPEED_TIER = "skilled"

_MAX_SPEED_MULTIPLIER = 3.0


class SpeedEnvelopeError(ValueError):
    """A requested speed-envelope value is unknown or out of bounds."""


def resolve_speed_tier(value: str | float | None) -> float:
    """Resolve a speed-tier name or numeric multiplier.

    ``None`` resolves to :data:`DEFAULT_SPEED_TIER`. Raises
    :class:`SpeedEnvelopeError` for an unknown tier name or a numeric value
    outside ``(0, _MAX_SPEED_MULTIPLIER]``.
    """
    if value is None:
        return _SPEED_TIERS[DEFAULT_SPEED_TIER]
    if isinstance(value, str):
        tier = value.strip()
        if tier in _SPEED_TIERS:
            return _SPEED_TIERS[tier]
        try:
            value = float(tier)
        except ValueError:
            raise SpeedEnvelopeError(
                f"unknown mouse-speed tier {value!r}; expected one of "
                f"{sorted(_SPEED_TIERS)} or a numeric multiplier"
            ) from None
    multiplier = float(value)
    if not (0.0 < multiplier <= _MAX_SPEED_MULTIPLIER):
        raise SpeedEnvelopeError(
            f"mouse-speed multiplier {multiplier} out of bounds "
            f"(0, {_MAX_SPEED_MULTIPLIER}]"
        )
    return multiplier


# ---------------------------------------------------------------------------
# Unitless pace dial (0-100) <-> multiplier mappings (mouse and typing).
# ---------------------------------------------------------------------------

SPEED_DIAL_MIN = 0
SPEED_DIAL_MAX = 100
SPEED_DIAL_DEFAULT = 50

_DIAL_ANCHORS: tuple[tuple[int, float], ...] = (
    (SPEED_DIAL_MIN, _SPEED_TIERS["calibrated"]),
    (SPEED_DIAL_DEFAULT, _SPEED_TIERS["skilled"]),
    (SPEED_DIAL_MAX, _SPEED_TIERS["fast"]),
)

SPEED_DIAL_MULTIPLIER_RANGE: tuple[float, float] = (
    _DIAL_ANCHORS[0][1],
    _DIAL_ANCHORS[-1][1],
)

TYPING_NEUTRAL_MULTIPLIER = 1.0
TYPING_DIAL_DEFAULT_MULTIPLIER = 1.25

_TYPING_DIAL_ANCHORS: tuple[tuple[int, float], ...] = (
    (SPEED_DIAL_MIN, 0.75),
    (SPEED_DIAL_DEFAULT, TYPING_DIAL_DEFAULT_MULTIPLIER),
    (SPEED_DIAL_MAX, 1.5),
)

_TYPING_SKILL_SPEEDUP = 0.45
TYPING_FAST_HUMAN_IKI_MS = 121.0

TYPING_DIAL_MULTIPLIER_RANGE: tuple[float, float] = (
    _TYPING_DIAL_ANCHORS[0][1],
    _TYPING_DIAL_ANCHORS[-1][1],
)


def _interpolate_dial(
    dial: int | float, anchors: tuple[tuple[int, float], ...]
) -> float:
    """Piecewise-linear dial -> multiplier over ``anchors``."""
    try:
        value = float(dial)
    except (TypeError, ValueError):
        raise SpeedEnvelopeError(f"speed dial must be a number, got {dial!r}") from None
    if not (SPEED_DIAL_MIN <= value <= SPEED_DIAL_MAX):
        raise SpeedEnvelopeError(
            f"speed dial {dial!r} out of bounds [{SPEED_DIAL_MIN}, {SPEED_DIAL_MAX}]"
        )
    for (lo_dial, lo_mult), (hi_dial, hi_mult) in pairwise(anchors):
        if value <= hi_dial:
            span = hi_dial - lo_dial
            frac = 0.0 if span == 0 else (value - lo_dial) / span
            return lo_mult + frac * (hi_mult - lo_mult)
    return anchors[-1][1]  # pragma: no cover


def _invert_dial(
    multiplier: float, anchors: tuple[tuple[int, float], ...]
) -> int:
    """Piecewise-linear multiplier -> dial over ``anchors``, clamped to ``[0, 100]``."""
    lo, hi = anchors[0][1], anchors[-1][1]
    m = max(lo, min(hi, float(multiplier)))
    for (lo_dial, lo_mult), (hi_dial, hi_mult) in pairwise(anchors):
        if m <= hi_mult:
            span = hi_mult - lo_mult
            frac = 0.0 if span == 0 else (m - lo_mult) / span
            return int(round(lo_dial + frac * (hi_dial - lo_dial)))
    return SPEED_DIAL_MAX  # pragma: no cover


def dial_to_multiplier(dial: int | float) -> float:
    """Map a mouse pace dial (0..100) to a speed multiplier in ``[1.0, 1.6]``."""
    return _interpolate_dial(dial, _DIAL_ANCHORS)


def typing_dial_to_multiplier(dial: int | float) -> float:
    """Map a typing pace dial (0..100) to a speed multiplier in ``[0.75, 1.5]``."""
    return _interpolate_dial(dial, _TYPING_DIAL_ANCHORS)


def typing_multiplier_to_dial(multiplier: float) -> int:
    """Inverse of :func:`typing_dial_to_multiplier`, clamped to ``[0, 100]``."""
    return _invert_dial(multiplier, _TYPING_DIAL_ANCHORS)


def multiplier_to_dial(multiplier: float) -> int:
    """Inverse of :func:`dial_to_multiplier`, clamped to ``[0, 100]``."""
    return _invert_dial(multiplier, _DIAL_ANCHORS)


def apply_speed(
    params: PersonaParams,
    speed: str | float | None = None,
    *,
    population: Population = DEFAULT_POPULATION,
) -> PersonaParams:
    """Return a new :class:`PersonaParams` shifted toward pointer ``speed``.

    Only raw velocity/timing traits are scaled; curve-shape traits pass through
    unchanged. All scaled traits are clamped back into ``population.ranges``.
    """
    multiplier = resolve_speed_tier(speed)
    ranges = population.ranges

    def clamp(name: str, value: float) -> float:
        lo, hi = ranges[name]
        if name == "peak_velocity_mean" and multiplier <= 0.85:
            # "natural" speed tier calibrates to relaxed human desktop pacing (<= 1600 px/s)
            lo = 1000.0
            hi = 1600.0
        return max(lo, min(hi, value))

    return replace(
        params,
        peak_velocity_mean=clamp("peak_velocity_mean", params.peak_velocity_mean * multiplier),
        scroll_peak_velocity=clamp(
            "scroll_peak_velocity", params.scroll_peak_velocity * multiplier
        ),
        pointer_speed=clamp("pointer_speed", params.pointer_speed * multiplier),
        skill=clamp("skill", params.skill * multiplier),
        fitts_a=clamp("fitts_a", params.fitts_a / multiplier),
        fitts_b=clamp("fitts_b", params.fitts_b / multiplier),
    )


def apply_typing_speed(
    params: PersonaParams,
    speed: str | float | None = None,
    *,
    population: Population = DEFAULT_POPULATION,
) -> PersonaParams:
    """Return a new :class:`PersonaParams` whose typing cadence is shifted.

    Scales ``iki_base`` and ``dwell_mean`` while leaving texture traits
    (``dwell_sd``, ``error_rate``, ``skill``, ``alpha_target``) untouched.
    Speed-ups are capped at :data:`TYPING_FAST_HUMAN_IKI_MS` and clamped to
    ``population.ranges``. ``speed=None`` applies :data:`TYPING_NEUTRAL_MULTIPLIER`.
    """
    multiplier = (
        TYPING_NEUTRAL_MULTIPLIER if speed is None else resolve_speed_tier(speed)
    )
    if multiplier > 1.0:
        effective = params.iki_base * (1.0 - _TYPING_SKILL_SPEEDUP * params.skill)
        multiplier = max(1.0, min(multiplier, effective / TYPING_FAST_HUMAN_IKI_MS))
    ranges = population.ranges

    def clamp(name: str, value: float) -> float:
        lo, hi = ranges[name]
        return max(lo, min(hi, value))

    return replace(
        params,
        iki_base=clamp("iki_base", params.iki_base / multiplier),
        dwell_mean=clamp("dwell_mean", params.dwell_mean / multiplier),
    )


# Guard: PersonaParams fields and population ranges must stay aligned.
assert tuple(f.name for f in fields(PersonaParams)) == tuple(_TRAIT_RANGES), (
    "PersonaParams fields must match _TRAIT_RANGES order"
)
