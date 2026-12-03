"""Adversarial bot-vs-human classifier benchmark harness.

Evaluates whether independent trained discriminators separate synthetic
trajectories from human (or synthetic-human proxy) corpora using established
kinematic and keystroke feature vectors (:mod:`human_kinematics.panel_features`).

Protocol (per modality — ``"mouse"`` or ``"keystroke"``):
  1. Build three populations: **ENGINE** (Plamondon Sigma-Lognormal + device
     stream / 1/f keystroke model), **BOT** (diverse naive baselines: linear,
     straight+jitter, symmetric min-jerk, sinusoid-bell, WindMouse; constant /
     white / round-ms typing), and **HUMAN** (real Balabit / CMU corpus when
     supplied, else a documented synthetic-human proxy or self-control).
  2. Cross-validate two discriminations and compute ROC-AUC with bootstrap 95%
     confidence intervals:
       * **bot-vs-human** — sanity arm (classifier must catch bots, AUC >= 0.80).
       * **engine-vs-human** — indistinguishability arm (target AUC near 0.50).

``scikit-learn`` is strictly optional: when installed, the harness uses
SVM-RBF, RandomForest, GradientBoosting, and LogisticRegression; when absent
(or when ``use_sklearn=False``), it falls back cleanly to pure-NumPy
standardized L2-logistic, diagonal LDA, and RBF kernel ridge classifiers with
exact Mann-Whitney U ROC-AUC and stratified K-fold cross-validation.
"""

from __future__ import annotations

import csv
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from sklearn.base import clone as _sklearn_clone
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score as _sklearn_roc_auc
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover - optional ML dependency
    _sklearn_clone = None
    GradientBoostingClassifier = RandomForestClassifier = LogisticRegression = None  # type: ignore[assignment,misc]
    _sklearn_roc_auc = None
    StratifiedKFold = cross_val_predict = Pipeline = StandardScaler = SVC = None  # type: ignore[assignment,misc]
    SKLEARN_AVAILABLE = False

from .keystroke import dwell_series, iki_series, type_plan
from .motor_env import to_device_stream
from .panel_features import (
    coalesce_observed,
    keystroke_feature_vector,
    mouse_feature_vector,
    resample_uniform,
)
from .persona import PersonaParams, fleet_personas
from .sigma_lognormal import MotorParams, generate_path
from .validate import _persona_motor
from .windmouse import wind_mouse_path

__all__ = [
    "SKLEARN_AVAILABLE",
    "ENGINE_INDIST_AUC",
    "ENGINE_INDIST_AUC_LOOSE",
    "BOT_SANITY_AUC",
    "Trajectory",
    "Keystroke",
    "CMU_TEXT",
    "AUCResult",
    "ClassifierResult",
    "PanelReport",
    "roc_auc_numpy",
    "make_classifiers",
    "cv_auc",
    "build_populations",
    "run_classifier_panel",
    "parse_balabit_session",
    "load_balabit_dir",
    "load_cmu",
    "segment_move_samples",
    "human_amplitudes",
]

Trajectory = np.ndarray  # (n, 3): x, y, t
Keystroke = tuple[list[float], list[float], list[float]]  # dwell_ms, iki_ms, flight_ms

ENGINE_INDIST_AUC = 0.55
ENGINE_INDIST_AUC_LOOSE = 0.60
BOT_SANITY_AUC = 0.80

CMU_TEXT = ".tie5Roanl"
_CMU_KEYS = 11

SEG_GAP_S = 0.4
SEG_MIN_SAMPLES = 16
SEG_MIN_DIST_PX = 60.0
SEG_MIN_DUR_S = 0.15
SEG_MAX_DUR_S = 6.0


# --------------------------------------------------------------------------- #
# Pure-NumPy metrics, CV, and fallback classifiers (zero sklearn dependency)
# --------------------------------------------------------------------------- #
def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via tie-averaged Mann-Whitney U rank sum (pure NumPy)."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    pos = yt == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(yt) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    # Average ranks (1-based) across exact ties.
    n = len(ys)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[pos]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _stratified_kfold_indices(
    y: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        for pos, sample_idx in enumerate(idx):
            folds[pos % n_splits].append(int(sample_idx))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y), dtype=int)
    for k in range(n_splits):
        te = np.array(sorted(folds[k]), dtype=int)
        mask = np.ones(len(y), dtype=bool)
        mask[te] = False
        tr = all_idx[mask]
        splits.append((tr, te))
    return splits


class _NumpyLogistic:
    """Standardized L2-regularized binary logistic regression (pure NumPy)."""

    def __init__(self, c: float = 1.0, max_iter: int = 200, lr: float = 0.15) -> None:
        self.c = float(c)
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def clone(self) -> _NumpyLogistic:
        return _NumpyLogistic(c=self.c, max_iter=self.max_iter, lr=self.lr)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NumpyLogistic:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 1e-8, sd, 1.0)
        Xs = (X - self.mean_) / self.scale_
        n, d = Xs.shape
        w = np.zeros(d, dtype=float)
        b = 0.0
        reg = 1.0 / (self.c * max(1, n))
        for _ in range(self.max_iter):
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            grad_w = (Xs.T @ err) / n + reg * w
            grad_b = float(err.mean())
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.w_ = w
        self.b_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None and self.w_ is not None
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        z = np.clip(Xs @ self.w_ + self.b_, -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])


class _NumpyDiagonalLDA:
    """Standardized diagonal linear discriminant / Gaussian log-odds (pure NumPy)."""

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = float(reg)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.mu0_: np.ndarray | None = None
        self.mu1_: np.ndarray | None = None
        self.var_: np.ndarray | None = None

    def clone(self) -> _NumpyDiagonalLDA:
        return _NumpyDiagonalLDA(reg=self.reg)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NumpyDiagonalLDA:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 1e-8, sd, 1.0)
        Xs = (X - self.mean_) / self.scale_
        x0 = Xs[y == 0]
        x1 = Xs[y == 1]
        self.mu0_ = x0.mean(axis=0)
        self.mu1_ = x1.mean(axis=0)
        self.var_ = 0.5 * (x0.var(axis=0) + x1.var(axis=0)) + self.reg
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert (
            self.mean_ is not None
            and self.scale_ is not None
            and self.mu0_ is not None
            and self.mu1_ is not None
            and self.var_ is not None
        )
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        d0 = np.sum(((Xs - self.mu0_) ** 2) / self.var_, axis=1)
        d1 = np.sum(((Xs - self.mu1_) ** 2) / self.var_, axis=1)
        return d0 - d1


class _NumpyRBFKernelRidge:
    """Standardized RBF kernel ridge discriminator (pure NumPy)."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = float(alpha)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.X_fit_: np.ndarray | None = None
        self.gamma_: float = 1.0
        self.dual_: np.ndarray | None = None

    def clone(self) -> _NumpyRBFKernelRidge:
        return _NumpyRBFKernelRidge(alpha=self.alpha)

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq_a = np.sum(A * A, axis=1, keepdims=True)
        sq_b = np.sum(B * B, axis=1, keepdims=True).T
        dist2 = np.maximum(0.0, sq_a + sq_b - 2.0 * (A @ B.T))
        return np.exp(-self.gamma_ * dist2)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NumpyRBFKernelRidge:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float) * 2.0 - 1.0
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd > 1e-8, sd, 1.0)
        Xs = (X - self.mean_) / self.scale_
        self.X_fit_ = Xs
        self.gamma_ = 1.0 / max(1, Xs.shape[1])
        K = self._rbf(Xs, Xs)
        K[np.diag_indices_from(K)] += self.alpha
        self.dual_ = np.linalg.solve(K, y)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert (
            self.mean_ is not None
            and self.scale_ is not None
            and self.X_fit_ is not None
            and self.dual_ is not None
        )
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return self._rbf(Xs, self.X_fit_) @ self.dual_


def _clone_estimator(est: Any) -> Any:
    if hasattr(est, "clone") and callable(est.clone):
        return est.clone()
    if _sklearn_clone is not None:
        return _sklearn_clone(est)
    raise TypeError(f"cannot clone estimator {est!r}")


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AUCResult:
    """One cross-validated ROC-AUC with bootstrap 95% CI and per-fold spread."""

    auc: float
    ci_lo: float
    ci_hi: float
    fold_mean: float
    fold_std: float

    @property
    def separability(self) -> float:
        """Two-sided separability ``max(auc, 1 - auc)`` (label-flip invariant)."""
        return max(self.auc, 1.0 - self.auc)


@dataclass(frozen=True)
class ClassifierResult:
    name: str
    bot_vs_human: AUCResult
    engine_vs_human: AUCResult

    @property
    def bot_detectable(self) -> bool:
        return self.bot_vs_human.auc >= BOT_SANITY_AUC

    @property
    def engine_indistinguishable(self) -> bool:
        return self.engine_vs_human.separability <= ENGINE_INDIST_AUC


@dataclass(frozen=True)
class PanelReport:
    channel: str
    human_source: str
    human_is_real: bool
    n_per_class: int
    n_features: int
    results: tuple[ClassifierResult, ...] = field(default_factory=tuple)

    @property
    def bot_sanity_pass(self) -> bool:
        return any(r.bot_detectable for r in self.results)

    @property
    def engine_indistinguishable(self) -> bool:
        return all(r.engine_indistinguishable for r in self.results)

    @property
    def max_engine_separability(self) -> float:
        return max((r.engine_vs_human.separability for r in self.results), default=0.0)

    @property
    def max_bot_auc(self) -> float:
        return max((r.bot_vs_human.auc for r in self.results), default=0.0)

    def summary(self) -> str:
        real = (
            "REAL corpus"
            if self.human_is_real
            else "SYNTHETIC PROXY (harness verification)"
        )
        lines = [
            f"=== Classifier panel: {self.channel} ===",
            f"human class      : {self.human_source} [{real}]",
            f"n per class      : {self.n_per_class}   features: {self.n_features}",
            "",
            f"{'classifier':<20} {'bot-vs-human AUC':>26} {'engine-vs-human AUC':>28}  verdict",
        ]
        for r in self.results:
            b, e = r.bot_vs_human, r.engine_vs_human
            verdict = "INDIST" if r.engine_indistinguishable else "separable"
            sanity = "" if r.bot_detectable else "  (!) weak-discriminator"
            lines.append(
                f"{r.name:<20} "
                f"{b.auc:>6.3f} [{b.ci_lo:.3f},{b.ci_hi:.3f}] "
                f"{e.auc:>6.3f} [{e.ci_lo:.3f},{e.ci_hi:.3f}] (sep {e.separability:.3f})  "
                f"{verdict}{sanity}"
            )
        lines += [
            "",
            f"bot-sanity pass (a real discriminator exists): {self.bot_sanity_pass} "
            f"(max bot AUC {self.max_bot_auc:.3f})",
            f"engine classifier-indistinguishable          : {self.engine_indistinguishable} "
            f"(max engine separability {self.max_engine_separability:.3f})",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Self-contained dataset builders & real-corpus parsers
# --------------------------------------------------------------------------- #
_COHORT_IDS = [f"panel-subject-{i:03d}" for i in range(48)]


def _engine_cohort(n: int | None = None) -> list[PersonaParams]:
    ids = _COHORT_IDS if n is None else _COHORT_IDS[: max(1, n)]
    return fleet_personas(ids, min_distance=0.18)


def _fitts_duration(amp: float, rng: np.random.Generator) -> float:
    ident = math.log2(amp / 24.0 + 1.0)
    mt = 0.10 + 0.14 * ident
    return float(mt * max(0.5, 1.0 + 0.2 * rng.standard_normal()))


def _endpoints(amp: float, rng: np.random.Generator) -> tuple[float, float, float, float]:
    ang = rng.uniform(0.0, 2.0 * math.pi)
    x0 = float(rng.uniform(100.0, 1800.0))
    y0 = float(rng.uniform(100.0, 1000.0))
    x1 = x0 + amp * math.cos(ang)
    y1 = y0 + amp * math.sin(ang)
    return x0, y0, x1, y1


def _engine_mouse(persona: PersonaParams, amp: float, seed: int) -> Trajectory:
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = _endpoints(amp, rng)
    motor: MotorParams = _persona_motor(persona)
    path = generate_path(x0, y0, x1, y1, params=motor, seed=seed)
    stream = to_device_stream(path, params=persona, seed=seed)
    return np.asarray(stream, dtype=float)


def _engine_keystroke(persona: PersonaParams, seed: int, text: str = CMU_TEXT) -> Keystroke:
    plan = type_plan(text, params=persona, seed=seed)
    dwell = dwell_series(plan)
    iki = iki_series(plan)
    flight = [(plan[i].down_t - plan[i - 1].up_t) * 1000.0 for i in range(1, len(plan))]
    return dwell, iki, flight


def _minjerk_profile(n: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, n)
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def _bot_straight_jitter(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    dur = _fitts_duration(amp, rng)
    n = max(8, int(round(dur * 80.0)))
    u = np.linspace(0.0, 1.0, n)
    x = x0 + u * (x1 - x0) + rng.normal(0.0, 1.5, n)
    y = y0 + u * (y1 - y0) + rng.normal(0.0, 1.5, n)
    t = np.round(np.linspace(0.0, dur, n) * 1000.0) / 1000.0
    return np.column_stack([np.round(x), np.round(y), t])


def _bot_linear(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    dur = _fitts_duration(amp, rng)
    n = max(8, int(round(dur * 100.0)))
    u = np.linspace(0.0, 1.0, n)
    x = np.round(x0 + u * (x1 - x0))
    y = np.round(y0 + u * (y1 - y0))
    t = np.round(np.linspace(0.0, dur, n) * 1000.0) / 1000.0
    return np.column_stack([x, y, t])


def _bot_minjerk_bell(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    dur = _fitts_duration(amp, rng)
    n = max(12, int(round(dur * 100.0)))
    s = _minjerk_profile(n)
    x = x0 + s * (x1 - x0) + rng.normal(0.0, 0.4, n)
    y = y0 + s * (y1 - y0) + rng.normal(0.0, 0.4, n)
    t = np.linspace(0.0, dur, n)
    return np.column_stack([x, y, t])


def _bot_sinusoid_bell(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    dur = _fitts_duration(amp, rng)
    n = max(24, int(round(dur * 125.0)))
    s = _minjerk_profile(n)
    t = np.linspace(0.0, dur, n)
    dx, dy = x1 - x0, y1 - y0
    seg = math.hypot(dx, dy) or 1.0
    perp = np.array([-dy, dx]) / seg
    bow = 0.05 * seg * np.sin(math.pi * np.linspace(0.0, 1.0, n))
    x = x0 + s * dx + bow * perp[0]
    y = y0 + s * dy + bow * perp[1]
    for _ in range(5):
        f = rng.uniform(8.0, 12.0)
        ph = rng.uniform(0.0, 2 * math.pi)
        ax = rng.uniform(0.0, 2 * math.pi)
        wave = 1.2 * np.sin(2 * math.pi * f * t + ph)
        x += math.cos(ax) * wave
        y += math.sin(ax) * wave
    x += rng.normal(0.0, 0.3, n)
    y += rng.normal(0.0, 0.3, n)
    return np.column_stack([x, y, t])


def _bot_windmouse(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    seed = int(rng.integers(0, 2**31 - 1))
    pts = wind_mouse_path(x0, y0, x1, y1, seed=seed)
    arr = np.asarray(pts, dtype=float)
    n = len(arr)
    dt = np.round(rng.uniform(6.0, 16.0, n)) / 1000.0
    t = np.concatenate([[0.0], np.cumsum(dt[:-1])])
    return np.column_stack([arr[:, 0], arr[:, 1], t])


_MOUSE_BOTS = (
    _bot_windmouse,
    _bot_straight_jitter,
    _bot_minjerk_bell,
    _bot_linear,
    _bot_sinusoid_bell,
)


def _sample_bot_mouse(n: int, amps: np.ndarray, seed: int) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    return [
        _MOUSE_BOTS[i % len(_MOUSE_BOTS)](float(amps[rng.integers(0, len(amps))]), rng)
        for i in range(n)
    ]


def _bot_keystroke_constant(n_keys: int, rng: np.random.Generator) -> Keystroke:
    dwell = list(np.full(n_keys, 55.0) + rng.normal(0.0, 1.0, n_keys))
    iki = list(np.full(n_keys - 1, 90.0) + rng.normal(0.0, 1.0, n_keys - 1))
    flight = [iki[i] - dwell[i] for i in range(n_keys - 1)]
    return dwell, iki, flight


def _bot_keystroke_white(n_keys: int, rng: np.random.Generator) -> Keystroke:
    dwell = list(rng.uniform(40.0, 120.0, n_keys))
    iki = list(rng.uniform(60.0, 220.0, n_keys - 1))
    flight = [iki[i] - dwell[i] for i in range(n_keys - 1)]
    return dwell, iki, flight


def _bot_keystroke_roundms(n_keys: int, rng: np.random.Generator) -> Keystroke:
    dwell = list(np.round(rng.uniform(45.0, 95.0, n_keys)))
    iki = list(np.round(rng.uniform(70.0, 180.0, n_keys - 1)))
    flight = [iki[i] - dwell[i] for i in range(n_keys - 1)]
    return dwell, iki, flight


_KEY_BOTS = (_bot_keystroke_constant, _bot_keystroke_white, _bot_keystroke_roundms)


def _sample_bot_keystroke(n: int, n_keys: int, seed: int) -> list[Keystroke]:
    rng = np.random.default_rng(seed)
    return [_KEY_BOTS[i % len(_KEY_BOTS)](n_keys, rng) for i in range(n)]


def _proxy_human_mouse(amp: float, rng: np.random.Generator) -> Trajectory:
    x0, y0, x1, y1 = _endpoints(amp, rng)
    dur = _fitts_duration(amp, rng)
    n = max(20, int(round(dur * rng.uniform(80.0, 130.0))))
    u = np.linspace(0.0, 1.0, n)
    speed = (u**1.5) * ((1.0 - u) ** 3.5)
    s = np.cumsum(speed)
    s = s / s[-1]
    under = rng.uniform(0.85, 0.95)
    prim = 0.82
    sx = np.where(s < prim, s / prim * under, under + (s - prim) / (1 - prim) * (1 - under))
    x = x0 + sx * (x1 - x0)
    y = y0 + sx * (y1 - y0)
    f = rng.uniform(7.0, 13.0)
    ph = rng.uniform(0.0, 2 * math.pi)
    t = np.linspace(0.0, dur, n)
    amp_tr = rng.uniform(0.4, 1.1)
    x += amp_tr * np.sin(2 * math.pi * f * t + ph) + rng.normal(0.0, 0.6, n)
    y += amp_tr * np.cos(2 * math.pi * f * t + ph) + rng.normal(0.0, 0.6, n)
    jitter = np.clip(1.0 + 0.25 * rng.standard_normal(n - 1), 0.4, 1.8)
    dt = (dur / (n - 1)) * jitter
    tt = np.concatenate([[0.0], np.cumsum(dt)])
    return np.column_stack([np.round(x), np.round(y), tt])


def _proxy_human_keystroke(n_keys: int, rng: np.random.Generator) -> Keystroke:
    dwell = list(np.clip(np.exp(rng.normal(math.log(75.0), 0.28, n_keys)), 40, 200))
    base = math.exp(rng.normal(math.log(150.0), 0.3))
    iki = []
    drift = 0.0
    for _ in range(n_keys - 1):
        drift = 0.85 * drift + 0.15 * rng.normal(0.0, 1.0)
        iki.append(max(20.0, base * math.exp(0.35 * drift)))
    flight = [iki[i] - dwell[i] for i in range(n_keys - 1)]
    return dwell, iki, flight


def _sample_proxy_mouse(n: int, amps: np.ndarray, seed: int) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    return [_proxy_human_mouse(float(amps[rng.integers(0, len(amps))]), rng) for _ in range(n)]


def _sample_proxy_keystroke(n: int, n_keys: int, seed: int) -> list[Keystroke]:
    rng = np.random.default_rng(seed)
    return [_proxy_human_keystroke(n_keys, rng) for _ in range(n)]


def _accept_segment(
    cur: list[tuple[float, float, float]],
    *,
    min_samples: int,
    min_dist_px: float,
    min_dur_s: float,
    max_dur_s: float,
) -> Trajectory | None:
    if len(cur) < min_samples:
        return None
    arr = np.asarray(cur, dtype=float)
    dur = float(arr[-1, 2] - arr[0, 2])
    dist = float(np.hypot(arr[-1, 0] - arr[0, 0], arr[-1, 1] - arr[0, 1]))
    if min_dur_s <= dur <= max_dur_s and dist >= min_dist_px:
        a = arr.copy()
        a[:, 2] -= a[0, 2]
        return a
    return None


def segment_move_samples(
    samples: list[tuple[float, float, float]],
    *,
    gap_s: float = SEG_GAP_S,
    min_samples: int = SEG_MIN_SAMPLES,
    min_dist_px: float = SEG_MIN_DIST_PX,
    min_dur_s: float = SEG_MIN_DUR_S,
    max_dur_s: float = SEG_MAX_DUR_S,
) -> list[Trajectory]:
    """Segment a continuous ``(x, y, t)`` move stream into discrete reaches."""
    segs: list[Trajectory] = []
    cur: list[tuple[float, float, float]] = []
    for x, y, t in samples:
        if cur and (t - cur[-1][2] > gap_s or t < cur[-1][2]):
            a = _accept_segment(
                cur, min_samples=min_samples, min_dist_px=min_dist_px,
                min_dur_s=min_dur_s, max_dur_s=max_dur_s,
            )
            if a is not None:
                segs.append(a)
            cur = []
        cur.append((float(x), float(y), float(t)))
    a = _accept_segment(
        cur, min_samples=min_samples, min_dist_px=min_dist_px,
        min_dur_s=min_dur_s, max_dur_s=max_dur_s,
    )
    if a is not None:
        segs.append(a)
    return segs


def parse_balabit_session(
    path: str,
    *,
    gap_s: float = SEG_GAP_S,
    min_samples: int = SEG_MIN_SAMPLES,
    min_dist_px: float = SEG_MIN_DIST_PX,
    min_dur_s: float = SEG_MIN_DUR_S,
    max_dur_s: float = SEG_MAX_DUR_S,
) -> list[Trajectory]:
    """Segment a Balabit Mouse Dynamics session CSV into trajectories."""
    segs: list[Trajectory] = []
    cur: list[tuple[float, float, float]] = []

    def flush() -> None:
        nonlocal cur
        a = _accept_segment(
            cur, min_samples=min_samples, min_dist_px=min_dist_px,
            min_dur_s=min_dur_s, max_dur_s=max_dur_s,
        )
        if a is not None:
            segs.append(a)
        cur = []

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                ct = float(row[1])
                x = float(row[4])
                y = float(row[5])
            except ValueError:
                continue
            if row[3] != "Move":
                flush()
                continue
            if cur and (ct - cur[-1][2] > gap_s or ct < cur[-1][2]):
                flush()
            cur.append((x, y, ct))
    flush()
    return segs


def load_balabit_dir(directory: str, *, limit: int | None = None, **kw: Any) -> list[Trajectory]:
    """Load and segment all Balabit session files under ``directory``."""
    if not os.path.isdir(directory):
        return []
    paths: list[str] = []
    for root, dirs, files in os.walk(directory):
        dirs.sort()
        for name in sorted(files):
            low = name.lower()
            if low.endswith(".csv") or low.startswith("session_"):
                paths.append(os.path.join(root, name))
    paths.sort()
    out: list[Trajectory] = []
    for path in paths:
        out.extend(parse_balabit_session(path, **kw))
        if limit is not None and len(out) >= limit:
            return out[:limit]
    return out


def load_cmu(path: str, *, limit: int | None = None) -> list[Keystroke]:
    """Parse a CMU Killourhy-Maxion keystroke CSV into ``(dwell, iki, flight)`` ms."""
    out: list[Keystroke] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        h_cols = [c for c in reader.fieldnames or [] if c.startswith("H.")]
        dd_cols = [c for c in reader.fieldnames or [] if c.startswith("DD.")]
        ud_cols = [c for c in reader.fieldnames or [] if c.startswith("UD.")]
        for row in reader:
            try:
                dwell = [float(row[c]) * 1000.0 for c in h_cols]
                iki = [float(row[c]) * 1000.0 for c in dd_cols]
                flight = [float(row[c]) * 1000.0 for c in ud_cols]
            except (ValueError, KeyError):
                continue
            out.append((dwell, iki, flight))
            if limit is not None and len(out) >= limit:
                break
    return out


def human_amplitudes(trajs: list[Trajectory]) -> np.ndarray:
    """Straight-line amplitudes of trajectories for amplitude-matched benchmarking."""
    amps = [float(np.hypot(a[-1, 0] - a[0, 0], a[-1, 1] - a[0, 1])) for a in trajs if len(a) >= 2]
    amps = [a for a in amps if a > 1.0]
    return np.asarray(amps, dtype=float) if amps else np.asarray([200.0, 400.0, 800.0])


# --------------------------------------------------------------------------- #
# Classifiers & Cross-validated ROC-AUC
# --------------------------------------------------------------------------- #
def make_classifiers(
    seed: int = 0, *, use_sklearn: bool = True
) -> list[tuple[str, Any, str]]:
    """Return ``(name, estimator, score_method)`` classifiers.

    Uses ``scikit-learn`` when available and ``use_sklearn=True``; otherwise
    returns the pure-NumPy fallback suite.
    """
    if use_sklearn and SKLEARN_AVAILABLE:
        return [
            (
                "svm_rbf",
                Pipeline([("sc", StandardScaler()), ("svc", SVC(kernel="rbf", C=2.0, gamma="scale"))]),
                "decision_function",
            ),
            (
                "random_forest",
                RandomForestClassifier(n_estimators=200, max_depth=None, random_state=seed, n_jobs=1),
                "predict_proba",
            ),
            (
                "gradient_boosting",
                GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=seed),
                "predict_proba",
            ),
            (
                "logistic",
                Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, C=1.0))]),
                "predict_proba",
            ),
        ]
    return [
        ("numpy_rbf_kernel", _NumpyRBFKernelRidge(alpha=0.25), "decision_function"),
        ("numpy_logistic", _NumpyLogistic(c=1.0, max_iter=200), "predict_proba"),
        ("numpy_diag_lda", _NumpyDiagonalLDA(reg=1e-3), "decision_function"),
    ]


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if _sklearn_roc_auc is not None:
        return float(_sklearn_roc_auc(y_true, y_score))
    return roc_auc_numpy(y_true, y_score)


def _bootstrap_auc_ci(
    y_true: np.ndarray, y_score: np.ndarray, *, n_boot: int, seed: int
) -> tuple[float, float, float]:
    auc = _roc_auc(y_true, y_score)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        boots.append(_roc_auc(yt, y_score[idx]))
    if not boots:
        return auc, auc, auc
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def cv_auc(
    X: np.ndarray,
    y: np.ndarray,
    estimator: Any,
    method: str,
    *,
    n_splits: int = 5,
    seed: int = 0,
    n_boot: int = 400,
) -> AUCResult:
    """Out-of-fold cross-validated ROC-AUC with bootstrap 95% CI."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n_splits = max(2, min(n_splits, int(np.bincount(y).min())))

    is_numpy_est = hasattr(estimator, "clone") and callable(estimator.clone)
    if not is_numpy_est and SKLEARN_AVAILABLE:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_predict(estimator, X, y, cv=skf, method=method, n_jobs=1)
        y_score = scores[:, 1] if scores.ndim == 2 else scores
        fold_aucs = []
        for _, test in skf.split(X, y):
            yt = y[test]
            if yt.min() != yt.max():
                fold_aucs.append(_roc_auc(yt, y_score[test]))
    else:
        splits = _stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
        y_score = np.zeros(len(y), dtype=float)
        fold_aucs = []
        for tr, te in splits:
            model = _clone_estimator(estimator)
            model.fit(X[tr], y[tr])
            raw = getattr(model, method)(X[te])
            fold_score = raw[:, 1] if np.ndim(raw) == 2 else raw
            y_score[te] = fold_score
            yt = y[te]
            if yt.min() != yt.max():
                fold_aucs.append(_roc_auc(yt, fold_score))

    fold_mean = float(np.mean(fold_aucs)) if fold_aucs else 0.5
    fold_std = float(np.std(fold_aucs)) if fold_aucs else 0.0
    auc, lo, hi = _bootstrap_auc_ci(y, y_score, n_boot=n_boot, seed=seed)
    return AUCResult(auc=auc, ci_lo=lo, ci_hi=hi, fold_mean=fold_mean, fold_std=fold_std)


def _mouse_matrix(trajs: list[np.ndarray]) -> np.ndarray:
    return np.array([mouse_feature_vector(t) for t in trajs], dtype=float)


def _keystroke_matrix(items: list[Keystroke]) -> np.ndarray:
    return np.array([keystroke_feature_vector(d, k, f) for (d, k, f) in items], dtype=float)


def _sanitize(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def build_populations(
    channel: str,
    n_per_class: int,
    *,
    seed: int,
    balabit_dir: str | None = None,
    cmu_path: str | None = None,
    human_source: str = "auto",
    observe_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, bool]:
    """Build ``(X_engine, X_human, X_bot, source_label, human_is_real)``."""
    rng = np.random.default_rng(seed)
    cohort = _engine_cohort()

    def _obs(trajs: list[np.ndarray]) -> list[np.ndarray]:
        if observe_hz is None:
            return trajs
        return [coalesce_observed(np.asarray(t, dtype=float), observe_hz) for t in trajs]

    if channel == "mouse":
        real: list[np.ndarray] = []
        if human_source in ("auto", "real") and balabit_dir:
            real = load_balabit_dir(balabit_dir, limit=n_per_class * 3)
        use_real = len(real) >= n_per_class and human_source != "proxy"
        if human_source == "real" and not use_real:
            raise RuntimeError("real Balabit corpus unavailable or too small")

        if human_source == "engine":
            amps = np.asarray([200.0, 400.0, 800.0, 1200.0])
            humans = [
                _engine_mouse(
                    cohort[(i + 7) % len(cohort)],
                    float(amps[rng.integers(0, len(amps))]),
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                for i in range(n_per_class)
            ]
            source, is_real = "engine-self-control", False
        elif use_real:
            humans = real[:n_per_class]
            amps = human_amplitudes(real)
            source, is_real = f"balabit ({len(real)} segs)", True
        else:
            _seed_amps = np.asarray([200.0, 400.0, 800.0, 1200.0])
            proxy = _sample_proxy_mouse(n_per_class, _seed_amps, seed + 1)
            amps = human_amplitudes(proxy)
            humans = _sample_proxy_mouse(n_per_class, amps, seed + 2)
            source, is_real = "proxy-human-mouse", False

        engine = [
            _engine_mouse(
                cohort[i % len(cohort)],
                float(amps[rng.integers(0, len(amps))]),
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            for i in range(n_per_class)
        ]
        bots = _sample_bot_mouse(n_per_class, amps, seed + 3)
        Xe = _mouse_matrix(_obs(engine))
        Xh = _mouse_matrix(_obs(humans))
        Xb = _mouse_matrix(_obs(bots))
        if observe_hz is not None:
            source += f" @obs{observe_hz:g}Hz"

    elif channel == "keystroke":
        real_k: list[Keystroke] = []
        if human_source in ("auto", "real") and cmu_path:
            real_k = load_cmu(cmu_path, limit=n_per_class * 4)
        use_real = len(real_k) >= n_per_class and human_source != "proxy"
        if human_source == "real" and not use_real:
            raise RuntimeError("real CMU corpus unavailable or too small")

        if human_source == "engine":
            humans_k = [
                _engine_keystroke(
                    cohort[(i + 7) % len(cohort)],
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                for i in range(n_per_class)
            ]
            source, is_real = "engine-self-control", False
        elif use_real:
            idx = np.linspace(0, len(real_k) - 1, n_per_class).astype(int)
            humans_k = [real_k[i] for i in idx]
            source, is_real = f"cmu ({len(real_k)} rows)", True
        else:
            humans_k = _sample_proxy_keystroke(n_per_class, _CMU_KEYS, seed + 2)
            source, is_real = "proxy-human-keystroke", False

        engine_k = [
            _engine_keystroke(
                cohort[i % len(cohort)], seed=int(rng.integers(0, 2**31 - 1))
            )
            for i in range(n_per_class)
        ]
        bots_k = _sample_bot_keystroke(n_per_class, _CMU_KEYS, seed + 3)
        Xe = _keystroke_matrix(engine_k)
        Xh = _keystroke_matrix(humans_k)
        Xb = _keystroke_matrix(bots_k)
    else:
        raise ValueError(f"unknown modality {channel!r} (expected 'mouse' or 'keystroke')")

    return _sanitize(Xe), _sanitize(Xh), _sanitize(Xb), source, is_real


def run_classifier_panel(
    channel: str = "mouse",
    *,
    n_per_class: int = 120,
    seed: int = 0,
    balabit_dir: str | None = None,
    cmu_path: str | None = None,
    human_source: str = "auto",
    observe_hz: float | None = None,
    n_splits: int = 5,
    n_boot: int = 400,
    use_sklearn: bool = True,
    classifiers: list[tuple[str, Any, str]] | None = None,
) -> PanelReport:
    """Run the adversarial bot-vs-human classifier benchmark harness."""
    Xe, Xh, Xb, source, is_real = build_populations(
        channel,
        n_per_class,
        seed=seed,
        balabit_dir=balabit_dir,
        cmu_path=cmu_path,
        human_source=human_source,
        observe_hz=observe_hz,
    )
    clfs = (
        classifiers
        if classifiers is not None
        else make_classifiers(seed, use_sklearn=use_sklearn)
    )
    n_feat = Xe.shape[1]

    m = min(len(Xe), len(Xh), len(Xb))
    Xe, Xh, Xb = Xe[:m], Xh[:m], Xb[:m]

    X_bh = np.vstack([Xb, Xh])
    y_bh = np.array([1] * len(Xb) + [0] * len(Xh))
    X_eh = np.vstack([Xe, Xh])
    y_eh = np.array([1] * len(Xe) + [0] * len(Xh))

    results: list[ClassifierResult] = []
    for name, est, method in clfs:
        bvh = cv_auc(
            X_bh, y_bh, _clone_estimator(est), method,
            n_splits=n_splits, seed=seed, n_boot=n_boot,
        )
        evh = cv_auc(
            X_eh, y_eh, _clone_estimator(est), method,
            n_splits=n_splits, seed=seed, n_boot=n_boot,
        )
        results.append(ClassifierResult(name=name, bot_vs_human=bvh, engine_vs_human=evh))

    return PanelReport(
        channel=channel,
        human_source=source,
        human_is_real=is_real,
        n_per_class=m,
        n_features=n_feat,
        results=tuple(results),
    )


def _velocity_sequences(trajs: list[np.ndarray], length: int = 64) -> np.ndarray:
    """Fixed-length, RMS-normalized ``(vx, vy)`` velocity sequences."""
    out = np.zeros((len(trajs), 2, length), dtype=np.float32)
    for i, tr in enumerate(trajs):
        rs = resample_uniform(np.asarray(tr, dtype=float))
        if len(rs) < 3:
            continue
        vx = np.diff(rs[:, 0])
        vy = np.diff(rs[:, 1])
        rms = float(np.sqrt(np.mean(vx**2 + vy**2))) or 1.0
        grid = np.linspace(0, len(vx) - 1, length)
        src = np.arange(len(vx))
        out[i, 0] = np.interp(grid, src, vx) / rms
        out[i, 1] = np.interp(grid, src, vy) / rms
    return out
