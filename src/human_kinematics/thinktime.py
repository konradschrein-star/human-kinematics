"""Macro think-time — cognitive pauses between deliberate HCI actions.

Other modules in this package model the kinematics *inside* an action: how the
hand travels (:mod:`sigma_lognormal`), how keys are struck (:mod:`keystroke`),
and how OS pointer ballistics/polling shape the stream (:mod:`motor_env`). This
module models the gap *between* actions — the interval a user spends looking,
reading, deciding, and re-aiming before the next deliberate act.

Properties modeled
------------------
* **Heavy-tailed** — right-skewed lognormal body (Barford & Crovella 1998;
  Downey 2001).
* **Class-dependent** — anchored to the Model Human Processor perceive-decide-act
  cycle (~240 ms; Card, Moran & Newell 1983), Hick-Hyman choice latency
  ``T = a + b * log2(n + 1)`` (Hick 1952; Hyman 1953), and speed-accuracy
  caution premiums on irreversible actions (Wickelgren 1977).
* **Autocorrelated** — ``1/f`` long-range dependence (Gilden 2001; Wagenmakers,
  Farrell & Ratcliff 2004) inherited from the shared arousal/fatigue latent
  (:mod:`.latent`) so think-time co-drifts with typing and pointing.
* **Lapse-prone** — additive lognormal attention lapses (Dinges & Powell 1985;
  Weissman et al. 2006) reproducing the ex-Gaussian right tail (Ratcliff 1993).

Model
-----
For action ``i`` with class ``c`` under subject ``p`` and unit-interval latent
``l_i`` (0 = fully alert, 0.5 = neutral, 1 = fully fatigued; ``z = Phi^-1(l)``)::

    log X_i = mu(c, p) + G_mu * z_i + sigma(c, p) * exp(G_sigma * z_i) * eps_i
    X_i     = clip(exp(log X_i) + B_i * L_i, floor, ceiling)
    B_i     ~ Bernoulli(lapse_rate(c, p) * exp(G_lambda * z_i))
    L_i     ~ LogNormal(lapse_mu, lapse_sigma)

Deterministic given ``(persona, seed)`` — no wall clock, no unseeded RNG.
``numpy`` only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from statistics import NormalDist
from typing import Any

import numpy as np

from .latent import latent_state
from .persona import DEFAULT_POPULATION as _DEFAULT_POPULATION
from .persona import PersonaParams

__all__ = [
    "THINK_TIME_VERSION",
    "ActionClass",
    "ThinkTimeParams",
    "params_for",
    "sample_pause",
    "pause_series",
    "latent_unit_series",
    "diagnostics",
    "TAIL_FACTOR",
]

#: Calibration schema version for recorded think-time transcripts.
THINK_TIME_VERSION = "v1"

_ND = NormalDist(0.0, 1.0)

#: Tail threshold multiple of the sample median reported in :func:`diagnostics`.
TAIL_FACTOR = 3.0


class ActionClass(StrEnum):
    """Semantic action class governing the pre-action cognitive pause."""

    NAVIGATE = "navigate"                          # move to another screen / menu
    READ = "read"                                  # take in a newly rendered region
    DECIDE = "decide"                              # choose between visible options
    TYPE_SHORT = "type_short"                      # prepare a short field entry
    TYPE_LONG = "type_long"                        # compose / enter a long field
    CLICK_SIMPLE = "click_simple"                  # a routine, reversible click
    CLICK_CONSEQUENTIAL = "click_consequential"    # Submit / Save / Delete
    DROPDOWN = "dropdown"                          # open, scan the list, pick
    VERIFY = "verify"                              # glance back to confirm result
    PAGE_WAIT = "page_wait"                        # wait for view / render settle


@dataclass(frozen=True)
class ThinkTimeParams:
    """Per-subject pause model: lognormal body plus occasional attention lapse.

    ``mu``/``sigma`` are in log-seconds (``exp(mu)`` is the body median).
    ``floor``/``ceiling`` bound the draw; ``lapse_rate`` is the per-action
    probability of an additive ``LogNormal(lapse_mu, lapse_sigma)`` lapse.
    """

    mu: float
    sigma: float
    floor: float
    ceiling: float
    lapse_rate: float
    lapse_mu: float
    lapse_sigma: float

    @property
    def median(self) -> float:
        """Median of the lognormal body (before lapses and clipping), seconds."""
        return math.exp(self.mu)


@dataclass(frozen=True)
class _Prior:
    """Population prior for one action class, before subject modulation."""

    median: float        # s     — body median for a mid-population subject
    sigma: float         # log-s — spread of the body
    floor: float         # s     — perceive-decide-act floor for this class
    ceiling: float       # s     — hard upper bound
    lapse_rate: float    # P(attention lapse) for a mid-population subject
    lapse_median: float  # s     — median added delay when a lapse fires
    lapse_sigma: float   # log-s — spread of the lapse delay
    hick_bits: float     # log2(n+1) choice bits priced at subject's b (s/bit)
    note: str


_CLASS_PRIOR: dict[ActionClass, _Prior] = {
    ActionClass.NAVIGATE: _Prior(
        1.10, 0.62, 0.20, 45.0, 0.030, 5.0, 0.75, 0.0,
        "locate a known menu entry and navigate",
    ),
    ActionClass.READ: _Prior(
        2.40, 0.70, 0.35, 90.0, 0.045, 8.0, 0.80, 0.0,
        "skim a newly rendered region (Brysbaert 238 wpm x ~25% attended)",
    ),
    ActionClass.DECIDE: _Prior(
        1.60, 0.68, 0.28, 60.0, 0.050, 7.0, 0.80, 3.0,
        "deliberate choice among ~7 visible alternatives (Hick-Hyman)",
    ),
    ActionClass.TYPE_SHORT: _Prior(
        0.75, 0.55, 0.18, 30.0, 0.020, 4.0, 0.70, 0.0,
        "retrieve a short string and place the hands",
    ),
    ActionClass.TYPE_LONG: _Prior(
        2.00, 0.72, 0.30, 90.0, 0.045, 9.0, 0.80, 0.0,
        "prepare or compose a paragraph before committing",
    ),
    ActionClass.CLICK_SIMPLE: _Prior(
        0.45, 0.52, 0.12, 20.0, 0.015, 3.5, 0.70, 0.0,
        "routine reversible click on a located target (MHP ~240 ms floor)",
    ),
    ActionClass.CLICK_CONSEQUENTIAL: _Prior(
        2.80, 0.75, 0.35, 120.0, 0.060, 11.0, 0.85, 1.0,
        "irreversible act — response-caution premium (Wickelgren 1977)",
    ),
    ActionClass.DROPDOWN: _Prior(
        1.35, 0.60, 0.25, 45.0, 0.035, 5.5, 0.75, 3.3,
        "open a control, scan ~8-9 options, commit (Hick-Hyman)",
    ),
    ActionClass.VERIFY: _Prior(
        0.85, 0.58, 0.18, 30.0, 0.025, 4.0, 0.70, 0.0,
        "confirmatory saccade + fixation on the field just edited",
    ),
    ActionClass.PAGE_WAIT: _Prior(
        1.70, 0.80, 0.25, 90.0, 0.040, 6.0, 0.80, 0.0,
        "environment-dominated page settle pause, widest body",
    ),
}


# --------------------------------------------------------------------------- #
# Subject modulation gains
# --------------------------------------------------------------------------- #
SKILL_MU_GAIN = 0.55
TEMPO_MU_GAIN = 0.35
_IKI_LO, _IKI_HI = 104.0, 480.0
SKILL_SIGMA_GAIN = 0.50
_ERROR_REF = 0.04
_LAPSE_MIN, _LAPSE_MAX = 0.0, 0.30

LATENT_MU_GAIN = 0.50
LATENT_SIGMA_GAIN = 0.18
LATENT_LAPSE_GAIN = 0.80

#: Clip on standard-normal z to keep the stated variance split bounded.
_Z_CLIP = 3.0

assert _CLASS_PRIOR.keys() == set(ActionClass), (
    "every ActionClass needs a population prior"
)

assert _DEFAULT_POPULATION.ranges["iki_base"] == (_IKI_LO, _IKI_HI), (
    "thinktime._IKI_LO/_IKI_HI must match persona's iki_base population range"
)


def _z_of(latent: float) -> float:
    """Map a unit-interval latent to its standard-normal z-score."""
    u = min(1.0 - 1e-9, max(1e-9, float(latent)))
    return max(-_Z_CLIP, min(_Z_CLIP, _ND.inv_cdf(u)))


def _unit(value: float, lo: float, hi: float) -> float:
    return min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))


def params_for(action: ActionClass, persona: PersonaParams) -> ThinkTimeParams:
    """Subject's pause model for one action class (before latent modulation).

    Modulated by ``skill`` (median and spread), ``iki_base`` (whole-subject
    tempo coupling), ``fitts_b`` (Hick-Hyman choice term), and ``error_rate``
    (attention lapse propensity). Deterministic and pure.
    """
    prior = _CLASS_PRIOR[ActionClass(action)]

    choice_s = float(persona.fitts_b) * prior.hick_bits
    median = prior.median + choice_s

    tempo = _unit(persona.iki_base, _IKI_LO, _IKI_HI)
    mu = (
        math.log(median)
        + SKILL_MU_GAIN * (0.5 - float(persona.skill))
        + TEMPO_MU_GAIN * (tempo - 0.5)
    )
    sigma = prior.sigma * (1.0 + SKILL_SIGMA_GAIN * (0.5 - float(persona.skill)))

    lapse_rate = prior.lapse_rate * (0.5 + float(persona.error_rate) / _ERROR_REF)
    lapse_rate = min(_LAPSE_MAX, max(_LAPSE_MIN, lapse_rate))

    return ThinkTimeParams(
        mu=mu,
        sigma=max(0.05, sigma),
        floor=prior.floor,
        ceiling=prior.ceiling,
        lapse_rate=lapse_rate,
        lapse_mu=math.log(prior.lapse_median),
        lapse_sigma=prior.lapse_sigma,
    )


def _uniform(rng: Any) -> float:
    """One uniform in ``(0, 1)`` from either ``random.Random`` or a numpy Generator."""
    u = float(rng.random())
    return min(1.0 - 1e-12, max(1e-12, u))


def _lognormal(rng: Any, mu: float, sigma: float) -> float:
    return math.exp(mu + sigma * _ND.inv_cdf(_uniform(rng)))


def sample_pause(
    action: ActionClass,
    persona: PersonaParams,
    *,
    latent: float,
    rng: Any,
) -> float:
    """Sample one pause in seconds given ``latent`` in ``[0, 1]`` and ``rng``.

    Draws exactly three uniforms in fixed order (body, lapse gate, lapse
    magnitude) for deterministic replay regardless of whether a lapse fires.
    """
    p = params_for(action, persona)
    z = _z_of(latent)

    mu = p.mu + LATENT_MU_GAIN * z
    sigma = p.sigma * math.exp(LATENT_SIGMA_GAIN * z)
    lapse_rate = min(_LAPSE_MAX, p.lapse_rate * math.exp(LATENT_LAPSE_GAIN * z))

    body = math.exp(mu + sigma * _ND.inv_cdf(_uniform(rng)))
    gate = _uniform(rng)
    lapse = _lognormal(rng, p.lapse_mu, p.lapse_sigma)

    value = body + (lapse if gate < lapse_rate else 0.0)
    return float(min(p.ceiling, max(p.floor, value)))


def latent_unit_series(
    n: int, *, alpha_target: float, seed: int
) -> list[float]:
    """The run's shared arousal/fatigue latent mapped to ``[0, 1]``."""
    if n <= 0:
        return []
    z = np.asarray(
        latent_state(n, alpha_target=alpha_target, seed=seed), dtype=float
    )
    if z.size == 1:
        return [0.5]
    sd = float(z.std())
    z = (z - z.mean()) / (sd if sd > 0.0 else 1.0)
    return [float(_ND.cdf(float(v))) for v in z]


def pause_series(
    actions: Sequence[ActionClass],
    persona: PersonaParams,
    *,
    seed: int,
    latent_series: Sequence[float] | None = None,
) -> list[float]:
    """Generate a full run's cognitive pauses sharing one 1/f arousal latent."""
    n = len(actions)
    if n == 0:
        return []

    if latent_series is None:
        latent = latent_unit_series(
            n, alpha_target=persona.alpha_target, seed=int(seed)
        )
    else:
        latent = [float(v) for v in latent_series]
        if len(latent) != n:
            raise ValueError(
                f"latent_series has {len(latent)} values but there are {n} actions"
            )

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x7B1A_C7ED]))
    return [
        sample_pause(a, persona, latent=lat, rng=rng)
        for a, lat in zip(actions, latent, strict=True)
    ]


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def _skewness(x: np.ndarray) -> float:
    """Fisher-Pearson sample skewness ``g1`` (0 for a symmetric sample)."""
    n = x.size
    if n < 3:
        return 0.0
    d = x - x.mean()
    m2 = float(np.mean(d ** 2))
    if m2 <= 0.0:
        return 0.0
    m3 = float(np.mean(d ** 3))
    return m3 / (m2 ** 1.5)


def _acf(x: np.ndarray, k: int) -> float:
    if k <= 0 or k >= x.size:
        return 0.0
    d = x - x.mean()
    denom = float(np.sum(d * d))
    if denom == 0.0:
        return 0.0
    return float(np.sum(d[: d.size - k] * d[k:]) / denom)


def diagnostics(samples: Sequence[float]) -> dict[str, float | int]:
    """Distribution and serial-structure summary of a pause series."""
    x = np.asarray(list(samples), dtype=float)
    n = x.size
    if n == 0:
        raise ValueError("diagnostics needs at least one sample")

    median = float(np.median(x))
    q1, q3 = (float(v) for v in np.percentile(x, [25.0, 75.0]))
    iqr = q3 - q1

    positive = x[x > 0.0]
    log_sd = float(np.log(positive).std()) if positive.size > 1 else 0.0
    lx = np.log(np.maximum(x, 1e-9))
    ranks = np.argsort(np.argsort(x)).astype(float)

    perm_rng = np.random.default_rng(0xACF_5EED)
    n_perm = 16
    acf1_shuffled = 0.0
    log_acf1_shuffled = 0.0
    for _ in range(n_perm):
        order = perm_rng.permutation(n)
        acf1_shuffled += _acf(x[order], 1)
        log_acf1_shuffled += _acf(lx[order], 1)
    acf1_shuffled /= n_perm
    log_acf1_shuffled /= n_perm

    lags = min(10, max(1, n - 1))
    return {
        "n": int(n),
        "median": median,
        "mean": float(x.mean()),
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "iqr_over_median": (iqr / median) if median > 0.0 else 0.0,
        "skew": _skewness(x),
        "log_sd": log_sd,
        "acf1": _acf(x, 1),
        "acf1_shuffled": acf1_shuffled,
        "log_acf1_shuffled": log_acf1_shuffled,
        "acf_mean_1_10": float(
            np.mean([_acf(x, k) for k in range(1, lags + 1)])
        ),
        "log_acf1": _acf(lx, 1),
        "log_acf_mean_1_10": float(
            np.mean([_acf(lx, k) for k in range(1, lags + 1)])
        ),
        "rank_acf1": _acf(ranks, 1),
        "tail_fraction": float(np.mean(x > TAIL_FACTOR * median)),
        "p95": float(np.percentile(x, 95.0)),
        "min": float(x.min()),
        "max": float(x.max()),
    }
