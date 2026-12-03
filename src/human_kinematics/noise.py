"""1/f (pink) colored-noise generators and their validation statistics.

Human timing and motion carry long-range serial correlation: their power
spectral density falls off like ``1/f^beta`` (pink), with spectral slope
``beta ~= 0.6-1.0`` and DFA exponent ``alpha ~= 0.75-1.0``. A naive i.i.d. RNG
is *white* (``beta = 0``, ``alpha = 0.5``) and is a primary tell of a synthetic
input stream. This module provides pure, deterministic (seed-keyed) generators
for colored noise plus the estimators used to verify it.

Public API
----------
Generators (deterministic given ``seed``):
  * :func:`voss_mccartney` -- streaming Voss-McCartney pink noise, ``beta ~= 1``.
  * :func:`timmer_koenig`  -- FFT synthesis of PSD proportional to ``1/f^beta``.
  * :func:`colored_marginal` -- Gaussian-copula colorer: the 1/f serial
    structure of ``beta`` with an arbitrary target marginal (via an inverse-CDF).

Statistics (for tests and the self-validation battery):
  * :func:`spectral_slope` -- beta estimate from a log-log periodogram fit.
  * :func:`dfa_alpha`      -- detrended-fluctuation-analysis exponent.
  * :func:`autocorr`       -- sample autocorrelation at lag ``k``.

All functions are pure: no globals, no I/O. ``numpy`` is used for the FFT and
linear algebra; seeded random draws go through :class:`random.Random` or
:class:`numpy.random.Generator` seeded explicitly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = [
    "voss_mccartney",
    "timmer_koenig",
    "colored_marginal",
    "spectral_slope",
    "dfa_alpha",
    "autocorr",
]


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def voss_mccartney(n: int, *, octaves: int = 16, seed: int) -> list[float]:
    """Streaming Voss-McCartney pink noise (``beta ~= 1``, O(1) per sample).

    Maintains ``octaves`` independent uniform "rows". Row ``k`` is refreshed
    every ``2**k`` samples (selected by the number of trailing zero bits of the
    running counter), so lower octaves change slowly and higher octaves quickly
    -- summing them yields an approximately ``1/f`` spectrum. The result is
    mean-centered.

    Parameters
    ----------
    n : number of samples to emit.
    octaves : number of octave rows; more octaves extend the ``1/f`` band to
        lower frequencies.
    seed : integer seed; identical seeds produce identical series.
    """
    if n <= 0:
        return []
    octaves = max(1, int(octaves))

    import random

    rng = random.Random(seed)
    rows = [rng.random() for _ in range(octaves)]
    total = sum(rows)
    out: list[float] = []
    for i in range(1, n + 1):
        # Index of the lowest set bit == number of trailing zeros of i
        k = (i & -i).bit_length() - 1
        if k >= octaves:
            k = octaves - 1
        total -= rows[k]
        rows[k] = rng.random()
        total += rows[k]
        out.append(total)

    mean = sum(out) / len(out)
    return [v - mean for v in out]


def timmer_koenig(n: int, *, beta: float = 1.0, seed: int) -> list[float]:
    """Timmer & Koenig (1995) FFT synthesis of a series with PSD proportional to ``1/f^beta``.

    Draws independent Gaussian real and imaginary Fourier coefficients whose
    variance scales as ``f^-beta``, enforces Hermitian symmetry (real Nyquist,
    zero DC so the series is mean-free), and inverse-FFTs to the time domain.
    Exact for arbitrary ``beta`` in roughly ``[0, 2]`` (``0`` = white,
    ``1`` = pink, ``2`` = brown/red).

    Parameters
    ----------
    n : number of samples.
    beta : spectral exponent of the target ``1/f^beta`` law.
    seed : integer seed; identical seeds produce identical series.
    """
    if n <= 0:
        return []
    if n == 1:
        return [0.0]

    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n, d=1.0)  # length n//2 + 1, freqs[0] == 0

    # Amplitude proportional to sqrt(PSD) proportional to f^(-beta/2); DC handled separately.
    scale = np.zeros_like(freqs)
    scale[1:] = freqs[1:] ** (-beta / 2.0)

    re = rng.standard_normal(freqs.size) * scale
    im = rng.standard_normal(freqs.size) * scale
    spectrum = re + 1j * im

    spectrum[0] = 0.0  # zero mean
    if n % 2 == 0:
        # Nyquist coefficient must be real for a real-valued inverse transform.
        spectrum[-1] = spectrum[-1].real

    series = np.fft.irfft(spectrum, n=n)
    return series.tolist()


def colored_marginal(
    n: int,
    *,
    beta: float,
    ppf: Callable[[float], float],
    seed: int,
) -> list[float]:
    """Gaussian-copula colorer: ``1/f^beta`` serial structure + arbitrary marginal.

    Generates a pink Gaussian series (its *rank order* carries the long-range
    ``1/f`` correlation), then warps it monotonically through the target inverse
    CDF ``ppf``. Because the map is rank-preserving, the output keeps the pink
    temporal structure while its marginal distribution matches ``ppf``.

    Parameters
    ----------
    n : number of samples.
    beta : spectral exponent for the underlying Gaussian pink series.
    ppf : inverse CDF (quantile function) of the desired marginal, a callable
        mapping a probability in ``(0, 1)`` to a value.
    seed : integer seed; identical seeds produce identical series.
    """
    if n <= 0:
        return []

    z = np.asarray(timmer_koenig(n, beta=beta, seed=seed), dtype=float)
    # Ranks 0..n-1 of the pink series (double argsort), mapped to midpoint
    # plotting positions in (0, 1) so the empirical marginal matches ``ppf``.
    ranks = np.argsort(np.argsort(z))
    u = (ranks + 0.5) / n
    return [float(ppf(float(ui))) for ui in u]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def spectral_slope(series: list[float]) -> float:
    """Estimate ``beta`` from a log-log fit of the periodogram (PSD ~ 1/f^beta).

    Power is averaged inside log-spaced frequency bins before the straight-line
    fit to reduce single-realization variance and log-periodogram bias. Returns
    the positive exponent (``beta = -slope``): ~0 for white, ~1 for pink.
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    n = x.size
    if n < 8:
        raise ValueError("spectral_slope needs at least 8 samples")

    psd = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)

    # Drop DC (index 0)
    freqs = freqs[1:]
    psd = psd[1:]
    keep = (freqs > 0) & (psd > 0)
    freqs = freqs[keep]
    psd = psd[keep]
    if freqs.size < 4:
        raise ValueError("not enough positive-power frequencies to fit")

    # Average power within log-spaced frequency bins
    edges = np.logspace(np.log10(freqs.min()), np.log10(freqs.max()), 31)
    idx = np.digitize(freqs, edges)
    lf: list[float] = []
    lp: list[float] = []
    for b in range(1, edges.size):
        sel = idx == b
        if np.any(sel):
            lf.append(np.log(freqs[sel].mean()))
            lp.append(np.log(psd[sel].mean()))
    slope = np.polyfit(np.asarray(lf), np.asarray(lp), 1)[0]
    return float(-slope)


def dfa_alpha(series: list[float]) -> float:
    """Detrended fluctuation analysis exponent ``alpha``.

    Integrates the mean-centered series, then for a set of log-spaced window
    sizes fits and removes a local linear trend in each non-overlapping window
    and measures the residual RMS fluctuation ``F(s)``. The slope of
    ``log F(s)`` vs ``log s`` is ``alpha``: ~0.5 for white noise, ~1.0 for pink
    (``alpha ~= (beta + 1) / 2``).
    """
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    n = x.size
    if n < 16:
        raise ValueError("dfa_alpha needs at least 16 samples")

    y = np.cumsum(x)
    scales = np.unique(
        np.floor(np.logspace(np.log10(4), np.log10(n // 4), 20)).astype(int)
    )
    scales = scales[scales >= 4]

    logs: list[float] = []
    logf: list[float] = []
    for s in scales:
        nseg = n // s
        if nseg < 1:
            continue
        # Detrend every length-s segment at once via vectorized least-squares fit.
        t = np.arange(s, dtype=float)
        segs = y[: nseg * s].reshape(nseg, s).T          # (s, nseg)
        design = np.column_stack([t, np.ones(s)])         # (s, 2)
        coef, *_ = np.linalg.lstsq(design, segs, rcond=None)  # (2, nseg)
        resid = segs - design @ coef                      # (s, nseg)
        logs.append(np.log(s))
        logf.append(0.5 * np.log(float(np.mean(resid ** 2))))

    slope = np.polyfit(np.asarray(logs), np.asarray(logf), 1)[0]
    return float(slope)


def autocorr(series: list[float], k: int) -> float:
    """Sample autocorrelation of ``series`` at lag ``k`` (normalized, lag-0 == 1)."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    if k == 0:
        return 1.0
    if k < 0:
        k = -k
    if k >= x.size:
        raise ValueError("lag k must be smaller than the series length")
    denom = float(np.sum(x * x))
    if denom == 0.0:
        return 0.0
    return float(np.sum(x[: x.size - k] * x[k:]) / denom)
