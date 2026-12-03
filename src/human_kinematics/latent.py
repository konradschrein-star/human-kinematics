"""Shared slow 1/f latent state ``s(t)`` — arousal/fatigue neuromotor driver.

One slow pink ``s(t)`` arousal/fatigue state per ``(subject, run)`` modulates
**every** per-event timing and motion family (pointer velocity noise, device
polling Δt, key hold dwell, inter-key intervals, cognitive pauses):

* every stream inherits genuine long-range ``1/f`` structure (rather than
  independent colored draws per modality), and
* concurrent streams **co-drift**: two streams sampled from the same ``s(t)``
  share a realistic detrended cross-correlation.

Design
------
``s(t)`` is generated from a fixed-length *master* pink series so that streams
of **different lengths share an aligned prefix**: stream A of length ``n_a``
uses ``s[:n_a]`` and stream B of length ``n_b`` uses ``s[:n_b]``. Every stream
derives ``s(t)`` from the **same** :func:`latent_seed` so a simulation run
shares one arousal state.

``alpha_target`` is a **DFA α** (0.75-1.0). The FFT synthesizer takes a spectral
**β** with ``α ≈ (β + 1) / 2`` (see :func:`alpha_to_beta`).

Pure: ``numpy`` + :mod:`.noise` only. Deterministic given ``(alpha_target, seed)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .noise import timmer_koenig

__all__ = [
    "LATENT_MASTER_LEN",
    "LATENT_GRID_HZ",
    "alpha_to_beta",
    "latent_seed",
    "latent_state",
    "latent_marginal",
    "latent_multiplier",
    "sample_at",
]

#: Master series length. Every stream slices an aligned prefix of ONE master
#: realization of this length (regardless of the stream's own ``n``), so
#: concurrent streams co-drift on their shared prefix and the measured spectral
#: slope stays stable across slice lengths. 8192 covers ~8 s at 1000 Hz.
LATENT_MASTER_LEN = 8192

#: Resolution (Hz) of the continuous-time latent grid used by :func:`sample_at`.
#: ``s(t)`` is a slow arousal/fatigue state; 20 Hz (50 ms) finely resolves the
#: arousal timescale while staying lightweight over multi-minute simulations.
LATENT_GRID_HZ = 20.0

#: Shared seed derivation. All per-event samplers XOR the run seed with this
#: constant so device Δt, IKI, dwell, and pauses draw the same arousal state.
_LATENT_SEED_XOR = 0x5A7E_5A7E_5A7E

# Output pink band. Downstream streams are exp-warped off the raw latent and
# carry finite-N periodogram bias, so the measured slope sits ~0.2-0.3 below the
# synthesis beta. Mapping the persona alpha_target range bijectively onto
# [_BETA_LO, _BETA_HI] individuates spectral color across the population without
# clamping collapse.
_ALPHA_LO, _ALPHA_HI = 0.75, 1.00
_BETA_LO, _BETA_HI = 0.85, 0.95


def alpha_to_beta(alpha_target: float) -> float:
    """Map a subject's DFA ``alpha_target`` to the synthesizer's spectral ``beta``.

    A monotone bijection of ``[0.75, 1.0]`` onto the pink synthesis band
    ``[0.85, 0.95]``: every distinct ``alpha_target`` yields a distinct
    ``beta``, preserving ``alpha↑ => redder`` while keeping finite-N realized
    slopes inside the human physiological band.
    """
    a = min(_ALPHA_HI, max(_ALPHA_LO, float(alpha_target)))
    frac = (a - _ALPHA_LO) / (_ALPHA_HI - _ALPHA_LO)
    return float(_BETA_LO + frac * (_BETA_HI - _BETA_LO))


def latent_seed(seed: int) -> int:
    """The shared latent seed for a run — every stream derives ``s(t)`` from this."""
    return int(seed) ^ _LATENT_SEED_XOR


def latent_state(
    n: int,
    *,
    alpha_target: float,
    seed: int,
    master_len: int = LATENT_MASTER_LEN,
) -> list[float]:
    """A zero-mean, unit-SD slice ``s[:n]`` of the run's shared pink latent.

    Generated from a length-``master_len`` master realization so prefixes of
    different-length streams stay index-aligned (co-drift). Same
    ``(alpha_target, seed)`` produces an identical master.
    """
    if n <= 0:
        return []
    length = int(master_len) if int(n) <= int(master_len) else int(n)
    beta = alpha_to_beta(alpha_target)
    z = np.asarray(timmer_koenig(length, beta=beta, seed=latent_seed(seed)), dtype=float)
    sd = float(z.std())
    z = (z - z.mean()) / (sd if sd > 0.0 else 1.0)
    return z[: int(n)].tolist()


def latent_multiplier(
    n: int,
    *,
    alpha_target: float,
    seed: int,
    gain: float,
) -> list[float]:
    """A **unit-mean** multiplicative pink modulation ``exp(gain * s)`` of length ``n``.

    ``s`` is the shared latent (:func:`latent_state`); exponentiating turns the
    additive log-domain drift into a strictly positive multiplier suitable for
    scaling intervals or amplitudes. Normalized to unit mean so it re-colors a
    series without shifting its marginal mean.
    """
    s = np.asarray(latent_state(n, alpha_target=alpha_target, seed=seed), dtype=float)
    if s.size == 0:
        return []
    m = np.exp(float(gain) * s)
    mean = float(m.mean())
    if mean > 0.0:
        m = m / mean
    return m.tolist()


def sample_at(
    times: list[float] | np.ndarray,
    *,
    alpha_target: float,
    seed: int,
    session_seconds: float | None = None,
    grid_hz: float = LATENT_GRID_HZ,
) -> list[float]:
    """Sample the run's shared latent ``s(t)`` at arbitrary wall-clock ``times`` (s).

    Synthesizes a single pink master on a uniform session-time grid and reads
    ``s`` at each event's actual wall-clock timestamp by linear interpolation.
    Streams overlapping in wall-clock time co-drift naturally; disjoint windows
    share no artificial correlation.

    Zero-mean, unit-SD. Deterministic given ``(alpha_target, seed)`` and grid.
    """
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return []
    t0 = float(t.min())
    span = float(t.max()) - t0
    session = float(session_seconds) if session_seconds is not None else span
    session = max(session, 1.0 / float(grid_hz))
    n_grid = max(16, int(round(session * float(grid_hz))) + 1)
    grid_t = t0 + np.linspace(0.0, session, n_grid)
    beta = alpha_to_beta(alpha_target)
    z = np.asarray(timmer_koenig(n_grid, beta=beta, seed=latent_seed(seed)), dtype=float)
    sd = float(z.std())
    z = (z - z.mean()) / (sd if sd > 0.0 else 1.0)
    return np.interp(t, grid_t, z).tolist()


def latent_marginal(
    latent: list[float],
    ppf: Callable[[float], float],
) -> list[float]:
    """Warp a latent series to an arbitrary marginal, preserving its 1/f rank order.

    Gaussian-copula mapping: the rank order of ``latent`` carries the ``1/f``
    serial structure; mapping ranks through the target inverse-CDF ``ppf`` yields
    a series with the exact target marginal and the shared latent's long memory.
    """
    z = np.asarray(latent, dtype=float)
    n = z.size
    if n == 0:
        return []
    ranks = np.argsort(np.argsort(z))
    u = (ranks + 0.5) / n
    return [float(ppf(float(ui))) for ui in u]
