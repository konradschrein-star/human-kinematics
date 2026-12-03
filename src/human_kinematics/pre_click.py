"""Pre-click dwell, button hold, double-click, chord, and hover timing plans.

Models human motor preparation between arriving on a target and pressing it:

* **Pre-press dwell inside target bounds.** After reaching a target, visual
  confirmation produces a log-normal dwell (median ~170 ms with a right tail up
  to ~1.1 s), slower for lower-skill subjects, accompanied by bounded 8-12 Hz
  physiological tremor offsets.
* **Hover without click.** Occasional inspection/hesitation episodes on
  non-commit controls (rest on target, move off, pause, return).
* **Button, key, double-click, and chord timing.** Log-normal, subject-scaled
  hold durations anchored to mouse-dynamics and keystroke corpora (Dhakal 2018).

Pure and deterministic given ``rng``; performs no OS interaction.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .persona import PersonaParams

__all__ = [
    "BUTTON_HOLD_MEDIAN_S", "DWELL_MAX_S", "DWELL_MEDIAN_S", "DWELL_MIN_S", "HOVER_RATE",
    "ChordPlan", "DwellPlan", "HoverPlan", "button_hold", "chord_plan", "double_click_plan",
    "hover_plan", "key_hold", "press_dwell", "settle_pause",
]

#: Pre-press dwell: log-normal around this median (s), clipped to [min, max].
DWELL_MEDIAN_S = 0.17
DWELL_SIGMA = 0.5
DWELL_MIN_S = 0.06
DWELL_MAX_S = 1.1
#: Probability that a non-commit target receives a hover-without-click episode.
HOVER_RATE = 0.07


@dataclass(frozen=True)
class DwellPlan:
    """Rest ``total_s`` on the target before mouse-down. ``drift`` holds tremor
    offsets ``(t_s, dx, dy)`` from the aim point, bounded within radius."""

    total_s: float
    drift: tuple[tuple[float, int, int], ...] = ()


@dataclass(frozen=True)
class HoverPlan:
    """Rest on the target for ``dwell_s`` without pressing, move off by
    ``(dx, dy)``, wait ``away_s``, then make the final approach."""

    dwell_s: float
    dx: int
    dy: int
    away_s: float


def _skill(persona: PersonaParams | None) -> float:
    return float(getattr(persona, "skill", 0.6)) if persona is not None else 0.6


def press_dwell(rng: random.Random, *, persona: PersonaParams | None = None,
                radius_px: float = 2.0) -> DwellPlan:
    """How long the pointer rests on the target before mouse-down, and its
    bounded physiological tremor drift (``radius_px=0`` keeps it stationary)."""
    skill = _skill(persona)
    median = DWELL_MEDIAN_S * (1.25 - 0.5 * skill)        # skill 0 -> x1.25, 1 -> x0.75
    total = math.exp(math.log(median) + DWELL_SIGMA * rng.gauss(0.0, 1.0))
    total = min(DWELL_MAX_S, max(DWELL_MIN_S, total))
    drift: list[tuple[float, int, int]] = []
    if radius_px >= 1.0:
        amp = float(getattr(persona, "tremor_amp", 0.8)) if persona is not None else 0.8
        freq = float(getattr(persona, "tremor_freq", 10.0)) if persona is not None else 10.0
        step = 1.0 / max(4.0, freq)
        t = step * rng.uniform(0.5, 1.5)
        x = y = 0.0
        r = min(radius_px, max(1.0, 2.0 * amp))
        while t < total - 0.02:
            x += rng.gauss(0.0, amp * 0.6)
            y += rng.gauss(0.0, amp * 0.6)
            d = math.hypot(x, y)
            if d > r:
                x, y = x * r / d, y * r / d
            point = (int(round(x)), int(round(y)))
            if not drift or point != drift[-1][1:]:
                drift.append((round(t, 4), point[0], point[1]))
            t += step * rng.uniform(0.6, 1.6)
    return DwellPlan(round(total, 4), tuple(drift))


def hover_plan(rng: random.Random, *, commit: bool, rate: float = HOVER_RATE,
               persona: PersonaParams | None = None) -> HoverPlan | None:
    """A hover-without-click episode for this target, or ``None``. Never fires
    for a commit target, and never when ``rate`` is 0."""
    if commit or rate <= 0.0 or rng.random() >= rate:
        return None
    skill = _skill(persona)
    dwell = min(2.5, max(0.25, math.exp(math.log(0.6 * (1.3 - 0.5 * skill))
                                        + 0.45 * rng.gauss(0.0, 1.0))))
    angle = rng.uniform(0.0, 2.0 * math.pi)
    dist = rng.uniform(40.0, 180.0)
    away = min(2.0, max(0.15, rng.lognormvariate(math.log(0.45), 0.5)))
    return HoverPlan(round(dwell, 3), int(dist * math.cos(angle)), int(dist * math.sin(angle)),
                     round(away, 3))


# --------------------------------------------------------------------------- #
# Button, key, double-click, and chord timing (log-normal, subject-scaled)
# --------------------------------------------------------------------------- #

#: Median mouse-button hold (down -> up) for a mid-skill subject, seconds.
BUTTON_HOLD_MEDIAN_S = 0.095
_BUTTON_HOLD_SIGMA = 0.28
_BUTTON_HOLD_RANGE = (0.045, 0.24)


def _lognormal(rng: random.Random, median: float, sigma: float, lo: float, hi: float) -> float:
    """Log-normal around ``median``, redrawn (then clipped) into ``[lo, hi]`` so
    the bounds do not pile probability mass on a single value."""
    v = median
    for _ in range(6):
        v = math.exp(math.log(median) + sigma * rng.gauss(0.0, 1.0))
        if lo <= v <= hi:
            return v
    return min(hi, max(lo, v))


def button_hold(rng: random.Random, *, persona: PersonaParams | None = None) -> float:
    """How long a mouse button stays down for one click, in seconds."""
    skill = _skill(persona)
    tempo = float(getattr(persona, "dwell_mean", 85.0)) / 85.0 if persona is not None else 1.0
    median = BUTTON_HOLD_MEDIAN_S * (1.15 - 0.3 * skill) * min(1.3, max(0.8, tempo))
    return round(_lognormal(rng, median, _BUTTON_HOLD_SIGMA, *_BUTTON_HOLD_RANGE), 4)


def key_hold(rng: random.Random, *, persona: PersonaParams | None = None) -> float:
    """How long one named key (Enter, Escape, Tab, arrow) is held, in seconds."""
    mean = float(getattr(persona, "dwell_mean", 85.0)) if persona is not None else 85.0
    sd = float(getattr(persona, "dwell_sd", 22.0)) if persona is not None else 22.0
    sigma = math.sqrt(math.log(1.0 + (sd / mean) ** 2))
    median = mean / math.sqrt(1.0 + (sd / mean) ** 2)
    return round(_lognormal(rng, median / 1000.0, max(0.15, sigma), 0.04, 0.22), 4)


@dataclass(frozen=True)
class ChordPlan:
    """A keyboard shortcut as a hand executes it: ``lead_s[i]`` after modifier
    ``i`` goes down before the next key goes down, ``hold_s`` the acting key's
    hold, and ``release_s[i]`` the gap after each release."""

    lead_s: tuple[float, ...]
    hold_s: float
    release_s: tuple[float, ...]


def chord_plan(rng: random.Random, n_keys: int, *,
               persona: PersonaParams | None = None) -> ChordPlan:
    """Timing of an ``n_keys`` chord (e.g. ``ctrl+a`` is 2): modifier lead(s),
    the acting key's hold, and release gaps."""
    n = max(1, int(n_keys))
    skill = _skill(persona)
    lead_median = 0.13 * (1.2 - 0.4 * skill)
    leads = tuple(round(_lognormal(rng, lead_median, 0.38, 0.06, 0.42), 4)
                  for _ in range(n - 1))
    hold = key_hold(rng, persona=persona)
    releases = tuple(round(_lognormal(rng, 0.06 * (1.2 - 0.4 * skill), 0.45, 0.018, 0.2), 4)
                     for _ in range(n))
    return ChordPlan(leads, hold, releases)


def double_click_plan(rng: random.Random, *,
                      persona: PersonaParams | None = None) -> tuple[float, float, float]:
    """``(first hold, inter-click gap, second hold)`` of a double click in seconds."""
    h1 = _lognormal(rng, 0.8 * button_hold(rng, persona=persona), 0.15, 0.04, 0.16)
    gap = _lognormal(rng, 0.11 * (1.15 - 0.3 * _skill(persona)), 0.3, 0.055, 0.22)
    h2 = _lognormal(rng, 0.8 * button_hold(rng, persona=persona), 0.15, 0.04, 0.16)
    return round(h1, 4), round(gap, 4), round(h2, 4)


def settle_pause(rng: random.Random, median_s: float, *, lo: float | None = None,
                 hi: float | None = None) -> float:
    """A short UI settle pause drawn log-normally around ``median_s``."""
    low = 0.7 * median_s if lo is None else float(lo)
    high = 2.6 * median_s if hi is None else float(hi)
    return round(_lognormal(rng, float(median_s), 0.25, low, high), 4)
