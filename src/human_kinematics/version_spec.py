"""Immutable kinematic version specifications: generator@code_sha plus population prior.

A **version** (``v1``..``v4`` plus historical linkability negative controls
``v5``/``v6``) is an immutable, cryptographically pinned specification:

* ``generator`` — a registered generator name, pinned to ``code_sha``;
* ``prior`` — the 22-trait population prior (one ``[lo, hi]`` range per
  :class:`~human_kinematics.persona.PersonaParams` field). A subject's trait
  vector is drawn deterministically from it by :func:`resolve_persona`, so a
  non-linkable version describes an entire population, never one individual;
* ``motor`` — bounded :class:`~human_kinematics.sigma_lognormal.MotorParams`
  overrides;
* ``flags`` — behavior switches (``hesitation``, ``text_area``, ``target_width``,
  ``think_time``, ``linkable``, ``historical``);
* ``modality_mix`` — input devices covered (mouse, trackpad, touch) and weights;
* ``speed`` — default pointer and typing speed multipliers/tiers.

Historical ``v5`` and ``v6`` survive as **zero-width priors** flagged
``linkable``: :func:`lint` and :func:`live_eligible` demonstrate why pinning a
single fixed persona vector collapses population diversity and fails structural
non-linkability checks.

Nothing in this module touches OS input APIs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .persona import (
    DEFAULT_POPULATION,
    LEGACY_FIXED_PERSONA_IDS,
    PersonaParams,
    Population,
    SpeedEnvelopeError,
    persona_params,
    resolve_speed_tier,
    trait_distance,
)

__all__ = [
    "GENERATORS",
    "MODALITIES",
    "TRAITS",
    "HARD_ENVELOPE",
    "MOTOR_OVERRIDE_ENVELOPE",
    "FLAG_DEFAULTS",
    "UNPINNED",
    "LEGACY_NAMESPACE",
    "NARROW_WIDTH_FRACTION",
    "PINNED_WIDTH_FRACTION",
    "PINNED_TRAITS_ERROR_COUNT",
    "VersionSpecError",
    "FrozenSpecTampered",
    "LintFinding",
    "VersionSpec",
    "derive",
    "diff",
    "lint",
    "live_eligible",
    "resolve_persona",
    "cohort_min_distance",
    "get_version",
    "verify_frozen",
    "FROZEN",
    "FROZEN_DIGESTS",
    "VERSIONS",
]

#: Registered pure-math trajectory generators.
GENERATORS: frozenset[str] = frozenset({"sigma_lognormal"})

#: Input modalities corresponding to ``sigma_lognormal.InputDevice``.
MODALITIES: tuple[str, ...] = ("mouse", "trackpad", "touch")

#: The 22 subject traits, in :class:`PersonaParams` field order.
TRAITS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(PersonaParams))

#: Code hard envelope for a population prior.
HARD_ENVELOPE: Mapping[str, tuple[float, float]] = MappingProxyType(
    {k: (float(lo), float(hi)) for k, (lo, hi) in DEFAULT_POPULATION.ranges.items()}
)

#: Bounded ``MotorParams`` overrides permitted inside a version specification.
MOTOR_OVERRIDE_ENVELOPE: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "peak_velocity_jitter": (0.0, 0.30),
        "tau_jitter": (0.0, 0.08),
        "peak_velocity_amp_exp": (0.0, 0.77),
        "peak_velocity_amp_max": (1.0, 3.0),
        "dwell_ms": (30.0, 100.0),
        "dwell_ms_sd": (5.0, 50.0),
        "arc_jitter": (0.0, 0.40),
        "meander_amp": (0.0, 0.06),
        "noise_gain": (0.0, 0.12),
    }
)

#: The six core flags serialized unconditionally into canonical JSON.
_CORE_FLAG_KEYS: frozenset[str] = frozenset(
    {"hesitation", "text_area", "target_width", "think_time", "linkable", "historical"}
)

#: Every supported version flag with its default value. Unknown flags are refused.
FLAG_DEFAULTS: Mapping[str, bool] = MappingProxyType(
    {
        "hesitation": False,    # cognitive hesitation latency before a reach
        "text_area": False,     # reading drift when lingering over a text region
        "target_width": False,  # price each reach with the actual target width W
        "think_time": False,    # subject think-time pauses between scenario steps
        "linkable": False,      # subjects share one degenerate behavioral fingerprint
        "historical": False,    # historical benchmark spec; may sit outside envelope
    }
)

#: ``code_sha`` of an unpinned draft specification.
UNPINNED = "unpinned"

#: Canonical persona namespace for the full default 22-trait population prior.
LEGACY_NAMESPACE = f"{DEFAULT_POPULATION.name}:{DEFAULT_POPULATION.version}"

#: A trait range narrower than this fraction of its envelope width is "narrow".
NARROW_WIDTH_FRACTION = 0.10

#: A trait range narrower than or equal to this fraction of its envelope width
#: is "pinned" near zero width.
PINNED_WIDTH_FRACTION = 0.01
PINNED_TRAITS_ERROR_COUNT = 4

_ID_RE = re.compile(r"^v([1-9][0-9]{0,5})$")
_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SPEED_KEYS = ("mouse", "typing")


class VersionSpecError(ValueError):
    """A version spec is malformed or violates the physiological hard envelope."""


class FrozenSpecTampered(RuntimeError):
    """A frozen spec no longer matches its pinned SHA-256 digest."""


@dataclass(frozen=True)
class LintFinding:
    """One lint result for a spec (``severity``: ``warning`` or ``error``)."""

    code: str
    severity: str
    message: str
    traits: tuple[str, ...] = ()


def _finite(value: Any, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise VersionSpecError(f"{what}: not a number: {value!r}") from None
    if not math.isfinite(out):
        raise VersionSpecError(f"{what}: not finite: {value!r}")
    return out


def _canon_speed(key: str, value: Any) -> str | float:
    if isinstance(value, bool) or value is None:
        raise VersionSpecError(f"speed.{key}: expected a tier name or a multiplier, got {value!r}")
    try:
        resolve_speed_tier(value)
    except SpeedEnvelopeError as exc:
        raise VersionSpecError(f"speed.{key}: {exc}") from None
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return float(stripped)
        except ValueError:
            return stripped
    return float(value)


def _prior_digest(prior: Mapping[str, tuple[float, float]]) -> str:
    blob = json.dumps({k: [lo, hi] for k, (lo, hi) in prior.items()}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _namespace_for(prior: Mapping[str, tuple[float, float]]) -> str:
    return f"prior:{_prior_digest(prior)[:16]}"


@dataclass(frozen=True)
class VersionSpec:
    """One immutable kinematic version specification."""

    id: str
    n: int
    generator: str
    code_sha: str
    prior: Mapping[str, tuple[float, float]]
    persona_namespace: str
    motor: Mapping[str, float] = field(default_factory=dict)
    flags: Mapping[str, bool] = field(default_factory=dict)
    modality_mix: Mapping[str, float] = field(default_factory=lambda: {"mouse": 1.0})
    speed: Mapping[str, str | float] = field(
        default_factory=lambda: {"mouse": "skilled", "typing": 1.0}
    )
    parent: str | None = None
    label: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        m = _ID_RE.match(str(self.id))
        if not m:
            raise VersionSpecError(f"id must look like 'v4', got {self.id!r}")
        if isinstance(self.n, bool) or int(self.n) != int(m.group(1)) or int(self.n) != self.n:
            raise VersionSpecError(f"id {self.id!r} and n={self.n!r} disagree")
        set_(self, "n", int(self.n))
        if self.generator not in GENERATORS:
            raise VersionSpecError(
                f"generator {self.generator!r} is not registered; known: {sorted(GENERATORS)}"
            )
        if self.code_sha != UNPINNED and not _SHA_RE.match(str(self.code_sha)):
            raise VersionSpecError(f"code_sha must be a hex commit sha or {UNPINNED!r}")
        if self.parent is not None and not _ID_RE.match(str(self.parent)):
            raise VersionSpecError(f"parent must be a version id, got {self.parent!r}")
        if not isinstance(self.label, str) or not isinstance(self.notes, str):
            raise VersionSpecError("label and notes must be text")
        ns = str(self.persona_namespace)
        if ":" not in ns or not ns.split(":", 1)[0] or not ns.split(":", 1)[1]:
            raise VersionSpecError(f"persona_namespace must be 'name:version', got {ns!r}")

        flags = dict(FLAG_DEFAULTS)
        for k, v in dict(self.flags).items():
            if k not in FLAG_DEFAULTS:
                raise VersionSpecError(f"unknown flag {k!r}; known: {sorted(FLAG_DEFAULTS)}")
            if not isinstance(v, bool):
                raise VersionSpecError(f"flag {k!r} must be true or false")
            flags[k] = v
        set_(self, "flags", MappingProxyType(flags))

        raw = dict(self.prior)
        unknown = set(raw) - set(TRAITS)
        missing = [t for t in TRAITS if t not in raw]
        if unknown:
            raise VersionSpecError(f"prior has unknown traits: {sorted(unknown)}")
        if missing:
            raise VersionSpecError(f"prior is missing traits: {missing}")
        prior: dict[str, tuple[float, float]] = {}
        outside: list[str] = []
        for name in TRAITS:
            pair = raw[name]
            try:
                lo_raw, hi_raw = pair
            except (TypeError, ValueError):
                raise VersionSpecError(f"prior.{name} must be [lo, hi]") from None
            lo = _finite(lo_raw, f"prior.{name}")
            hi = _finite(hi_raw, f"prior.{name}")
            if lo > hi:
                raise VersionSpecError(f"prior.{name}: lo {lo} > hi {hi}")
            env_lo, env_hi = HARD_ENVELOPE[name]
            if lo < env_lo or hi > env_hi:
                outside.append(name)
            prior[name] = (lo, hi)
        if outside and not flags["historical"]:
            raise VersionSpecError(
                f"prior leaves the code hard envelope for {outside} "
                f"(envelope: {[(t, HARD_ENVELOPE[t]) for t in outside]})"
            )
        set_(self, "prior", MappingProxyType(prior))

        motor: dict[str, float] = {}
        for k, v in dict(self.motor).items():
            if k not in MOTOR_OVERRIDE_ENVELOPE:
                raise VersionSpecError(
                    f"motor override {k!r} is not allowed; allowed: {sorted(MOTOR_OVERRIDE_ENVELOPE)}"
                )
            val = _finite(v, f"motor.{k}")
            lo, hi = MOTOR_OVERRIDE_ENVELOPE[k]
            if not (lo <= val <= hi):
                raise VersionSpecError(f"motor.{k}={val} outside [{lo}, {hi}]")
            motor[k] = val
        set_(self, "motor", MappingProxyType(dict(sorted(motor.items()))))

        mix: dict[str, float] = {}
        for k, v in dict(self.modality_mix).items():
            if k not in MODALITIES:
                raise VersionSpecError(f"modality {k!r} unknown; known: {list(MODALITIES)}")
            w = _finite(v, f"modality_mix.{k}")
            if w <= 0.0:
                raise VersionSpecError(f"modality_mix.{k} must be > 0 (drop it instead)")
            mix[k] = w
        if not mix or abs(sum(mix.values()) - 1.0) > 1e-9:
            raise VersionSpecError(f"modality_mix weights must sum to 1, got {mix}")
        set_(self, "modality_mix", MappingProxyType({k: mix[k] for k in MODALITIES if k in mix}))

        sp = dict(self.speed)
        if set(sp) != set(_SPEED_KEYS):
            raise VersionSpecError(f"speed needs exactly {list(_SPEED_KEYS)}, got {sorted(sp)}")
        set_(self, "speed", MappingProxyType({k: _canon_speed(k, sp[k]) for k in _SPEED_KEYS}))

    @property
    def generator_ref(self) -> str:
        """``generator@code_sha`` identifier for benchmark transcripts."""
        return f"{self.generator}@{self.code_sha}"

    @property
    def population(self) -> Population:
        """The prior as a :class:`Population` in this spec's persona namespace."""
        name, version = self.persona_namespace.rsplit(":", 1)
        return Population(name=name, version=version, ranges=dict(self.prior))

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical JSON-safe dictionary."""
        return {
            "id": self.id,
            "n": self.n,
            "generator": self.generator,
            "code_sha": self.code_sha,
            "prior": {k: [lo, hi] for k, (lo, hi) in self.prior.items()},
            "persona_namespace": self.persona_namespace,
            "motor": dict(self.motor),
            "flags": {
                k: v
                for k, v in self.flags.items()
                if k in _CORE_FLAG_KEYS or v != FLAG_DEFAULTS[k]
            },
            "modality_mix": dict(self.modality_mix),
            "speed": dict(self.speed),
            "parent": self.parent,
            "label": self.label,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VersionSpec:
        known = {f.name for f in dataclasses.fields(cls)}
        extra = set(data) - known
        if extra:
            raise VersionSpecError(f"unknown spec fields: {sorted(extra)}")
        try:
            prior = {k: tuple(v) for k, v in dict(data["prior"]).items()}
            return cls(
                id=data["id"],
                n=data["n"],
                generator=data["generator"],
                code_sha=data["code_sha"],
                prior=prior,
                persona_namespace=data["persona_namespace"],
                motor=dict(data.get("motor") or {}),
                flags=dict(data.get("flags") or {}),
                modality_mix=dict(data.get("modality_mix") or {"mouse": 1.0}),
                speed=dict(data.get("speed") or {}),
                parent=data.get("parent"),
                label=data.get("label", ""),
                notes=data.get("notes", ""),
            )
        except KeyError as exc:
            raise VersionSpecError(f"spec is missing field {exc.args[0]!r}") from None
        except TypeError as exc:
            raise VersionSpecError(f"spec is malformed: {exc}") from None

    def digest(self) -> str:
        """SHA-256 of the canonical JSON of :meth:`to_dict` (64 hex chars)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Derivation & diff helpers
# --------------------------------------------------------------------------- #
def derive(
    parent: VersionSpec,
    *,
    id: str,  # noqa: A002
    n: int,
    prior: Mapping[str, tuple[float, float]] | None = None,
    motor: Mapping[str, float] | None = None,
    flags: Mapping[str, bool] | None = None,
    modality_mix: Mapping[str, float] | None = None,
    speed: Mapping[str, str | float] | None = None,
    generator: str | None = None,
    code_sha: str = UNPINNED,
    label: str = "",
    notes: str = "",
) -> VersionSpec:
    """Derive a new experimental version spec from ``parent``."""
    new_prior = dict(parent.prior)
    for k, v in dict(prior or {}).items():
        if k not in new_prior:
            raise VersionSpecError(f"prior has unknown trait {k!r}")
        new_prior[k] = tuple(v)  # type: ignore[assignment]
    new_flags = {k: v for k, v in parent.flags.items() if k not in ("historical", "linkable")}
    new_flags.update(dict(flags or {}))
    if new_flags.get("historical"):
        raise VersionSpecError(
            "a derived version is never historical; only the frozen v1-v6 are"
        )
    new_motor = dict(parent.motor)
    new_motor.update(dict(motor or {}))
    new_speed = dict(parent.speed)
    new_speed.update(dict(speed or {}))
    same_prior = all(
        tuple(map(float, new_prior[k])) == tuple(parent.prior[k]) for k in TRAITS
    )
    try:
        namespace = parent.persona_namespace if same_prior else _namespace_for(
            {k: (float(new_prior[k][0]), float(new_prior[k][1])) for k in TRAITS}
        )
    except (TypeError, ValueError, IndexError):
        namespace = "invalid:prior"
    return VersionSpec(
        id=id,
        n=n,
        generator=generator or parent.generator,
        code_sha=code_sha,
        prior=new_prior,
        persona_namespace=namespace,
        motor=new_motor,
        flags=new_flags,
        modality_mix=dict(modality_mix) if modality_mix is not None else dict(parent.modality_mix),
        speed=new_speed,
        parent=parent.id,
        label=label,
        notes=notes,
    )


def _flatten(spec: VersionSpec) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("generator", "code_sha", "persona_namespace", "parent", "label", "notes"):
        out[key] = getattr(spec, key)
    for group in ("prior", "motor", "flags", "modality_mix", "speed"):
        for k, v in getattr(spec, group).items():
            out[f"{group}.{k}"] = v
    return out


def diff(a: VersionSpec, b: VersionSpec) -> dict[str, tuple[Any, Any]]:
    """Changed fields from ``a`` to ``b`` as ``{"prior.fitts_a": (old, new)}``."""
    fa, fb = _flatten(a), _flatten(b)
    return {
        k: (fa.get(k), fb.get(k))
        for k in sorted(set(fa) | set(fb))
        if fa.get(k) != fb.get(k)
    }


# --------------------------------------------------------------------------- #
# Lint and eligibility checks
# --------------------------------------------------------------------------- #
def lint(spec: VersionSpec) -> tuple[LintFinding, ...]:
    """Audit a version spec for degenerate priors, envelope violations, or linkability."""
    findings: list[LintFinding] = []
    narrow: list[str] = []
    pinned: list[str] = []
    outside: list[str] = []
    for name, (lo, hi) in spec.prior.items():
        env_lo, env_hi = HARD_ENVELOPE[name]
        env_width = env_hi - env_lo
        width = hi - lo
        if width < NARROW_WIDTH_FRACTION * env_width:
            narrow.append(name)
        if width <= PINNED_WIDTH_FRACTION * env_width:
            pinned.append(name)
        if lo < env_lo or hi > env_hi:
            outside.append(name)
    if len(narrow) * 2 > len(TRAITS):
        zero = sum(1 for t in narrow if spec.prior[t][0] == spec.prior[t][1])
        findings.append(
            LintFinding(
                "narrow_prior",
                "error",
                f"subjects will be near-identical -> linkable: {len(narrow)} of "
                f"{len(TRAITS)} traits are narrower than "
                f"{int(NARROW_WIDTH_FRACTION * 100)}% of the envelope ({zero} have zero width)",
                tuple(narrow),
            )
        )
    elif len(pinned) >= PINNED_TRAITS_ERROR_COUNT:
        zero = sum(1 for t in pinned if spec.prior[t][0] == spec.prior[t][1])
        findings.append(
            LintFinding(
                "narrow_prior",
                "error",
                f"subjects share degenerate pinned traits -> linkable: {len(pinned)} of "
                f"{len(TRAITS)} traits are pinned within "
                f"{int(PINNED_WIDTH_FRACTION * 100)}% of the envelope ({zero} have zero width)",
                tuple(pinned),
            )
        )
    if outside:
        findings.append(
            LintFinding(
                "outside_envelope",
                "error",
                f"{len(outside)} traits lie outside the code hard envelope",
                tuple(outside),
            )
        )
    if spec.flags["linkable"]:
        findings.append(
            LintFinding(
                "linkable_flag",
                "error",
                "flagged linkable: every subject would share one behavioral "
                "fingerprint; this version must not be used for population studies",
            )
        )
    if spec.code_sha == UNPINNED:
        findings.append(
            LintFinding("unpinned_code", "warning", "not pinned to a code commit yet")
        )
    return tuple(findings)


def live_eligible(spec: VersionSpec) -> bool:
    """True when :func:`lint` reports no errors and ``code_sha`` is pinned."""
    return not any(f.severity == "error" for f in lint(spec)) and spec.code_sha != UNPINNED


# --------------------------------------------------------------------------- #
# Subject persona resolution
# --------------------------------------------------------------------------- #
def get_version(version: VersionSpec | str) -> VersionSpec:
    """Return a spec as given or look up a registered version id (``v1``..``v6``)."""
    if isinstance(version, VersionSpec):
        return version
    if version in FROZEN:
        return FROZEN[version]
    if version in VERSIONS:
        return VERSIONS[version]
    raise KeyError(f"unknown version {version!r}; known: {list(VERSIONS)}")


def resolve_persona(version: VersionSpec | str, persona_id: str) -> PersonaParams:
    """Deterministically resolve the 22-trait :class:`PersonaParams` for ``persona_id``
    under ``version``."""
    spec = get_version(version)
    if not isinstance(persona_id, str) or not persona_id.strip():
        raise ValueError("persona_id must be a non-empty string (one persona per subject)")
    if persona_id in LEGACY_FIXED_PERSONA_IDS:
        raise ValueError(
            f"persona_id {persona_id!r} is a legacy fixed-vector id; it would give every "
            f"subject that uses it the same persona"
        )
    return persona_params(persona_id, population=spec.population)


def cohort_min_distance(version: VersionSpec | str, persona_ids: Iterable[str]) -> float:
    """Smallest pairwise normalized trait distance across ``persona_ids`` under ``version``."""
    ids = list(persona_ids)
    if len(ids) < 2:
        raise ValueError("need at least two persona ids")
    people = [resolve_persona(version, pid) for pid in ids]
    best = math.inf
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            best = min(best, trait_distance(people[i], people[j], population=DEFAULT_POPULATION))
    return float(best)


# --------------------------------------------------------------------------- #
# Frozen benchmark versions v1-v4 + historical linkability controls v5-v6
# --------------------------------------------------------------------------- #
_FROZEN_CODE_SHA = "31c84e32"

_DEFAULT_PRIOR: dict[str, tuple[float, float]] = {
    "fitts_a": (0.035, 0.085),
    "fitts_b": (0.026, 0.046),
    "peak_velocity_mean": (2200.0, 4200.0),
    "movement_time_tau": (0.15, 0.45),
    "submovement_rate": (0.15, 0.30),
    "undershoot_ratio": (0.85, 0.95),
    "overshoot_rate": (0.0, 0.30),
    "arc_bias": (-1.0, 1.0),
    "tremor_amp": (0.3, 1.5),
    "tremor_freq": (8.0, 12.0),
    "dpi": (400.0, 3200.0),
    "pointer_speed": (0.4, 1.6),
    "dwell_mean": (72.0, 118.0),
    "dwell_sd": (12.0, 32.0),
    "iki_base": (104.0, 480.0),
    "error_rate": (0.01, 0.07),
    "alpha_target": (0.75, 1.0),
    "scroll_fling_fraction": (0.5, 0.9),
    "scroll_peak_velocity": (900.0, 2600.0),
    "scroll_decay_tau": (205.0, 445.0),
    "watch_fraction_bias": (0.0, 1.0),
    "skill": (0.0, 1.0),
}

_V5_VECTOR: dict[str, float] = {
    "fitts_a": 0.075,
    "fitts_b": 0.042,
    "peak_velocity_mean": 1400.0,
    "movement_time_tau": 0.35,
    "submovement_rate": 0.18,
    "undershoot_ratio": 0.92,
    "overshoot_rate": 0.06,
    "arc_bias": 0.08,
    "tremor_amp": 0.5,
    "tremor_freq": 9.8,
    "dpi": 1000.0,
    "pointer_speed": 1.0,
    "dwell_mean": 82.0,
    "dwell_sd": 18.0,
    "iki_base": 180.0,
    "error_rate": 0.02,
    "alpha_target": 0.88,
    "scroll_fling_fraction": 0.35,
    "scroll_peak_velocity": 800.0,
    "scroll_decay_tau": 0.28,
    "watch_fraction_bias": 0.0,
    "skill": 0.80,
}

_V6_VECTOR: dict[str, float] = {
    "fitts_a": 0.070,
    "fitts_b": 0.040,
    "peak_velocity_mean": 1350.0,
    "movement_time_tau": 0.34,
    "submovement_rate": 0.16,
    "undershoot_ratio": 0.92,
    "overshoot_rate": 0.05,
    "arc_bias": 0.07,
    "tremor_amp": 0.45,
    "tremor_freq": 10.2,
    "dpi": 1000.0,
    "pointer_speed": 1.0,
    "dwell_mean": 80.0,
    "dwell_sd": 16.0,
    "iki_base": 175.0,
    "error_rate": 0.02,
    "alpha_target": 0.90,
    "scroll_fling_fraction": 0.35,
    "scroll_peak_velocity": 820.0,
    "scroll_decay_tau": 0.28,
    "watch_fraction_bias": 0.0,
    "skill": 0.82,
}

_PROVENANCE = (
    " Transcribed on 2026-10-24 from the old Cockpit Motion Lab iteration list; "
    "the prior is the code's prior at that date, the original runs used older "
    "code whose commit was not recorded. All lab runs of the old Cockpit typed "
    "at 1.0x (it never applied a typing dial); live nodes today type at the "
    "typing dial's default (50 -> 1.25x)."
)


def _zero_width(vector: Mapping[str, float]) -> dict[str, tuple[float, float]]:
    return {k: (float(v), float(v)) for k, v in vector.items()}


def _frozen(
    n: int,
    *,
    label: str,
    notes: str,
    mouse: str,
    prior: Mapping[str, tuple[float, float]],
    namespace: str,
    modality_mix: Mapping[str, float],
    flags: Mapping[str, bool],
    parent: str | None,
) -> VersionSpec:
    return VersionSpec(
        id=f"v{n}",
        n=n,
        generator="sigma_lognormal",
        code_sha=_FROZEN_CODE_SHA,
        prior=dict(prior),
        persona_namespace=namespace,
        motor={},
        flags={"historical": True, **flags},
        modality_mix=dict(modality_mix),
        speed={"mouse": mouse, "typing": 1.0},
        parent=parent,
        label=label,
        notes=notes + _PROVENANCE,
    )


_ALL_DEVICES = {"mouse": 0.5, "trackpad": 0.25, "touch": 0.25}

FROZEN: Mapping[str, VersionSpec] = MappingProxyType(
    {
        "v1": _frozen(
            1,
            label="v1 - corpus-fit motion",
            notes="The first shipped engine at the persona's unmodified corpus-fit pace "
            "(speed multiplier 1.0, before the N13 speed calibration).",
            mouse="calibrated",
            prior=_DEFAULT_PRIOR,
            namespace=LEGACY_NAMESPACE,
            modality_mix={"mouse": 1.0},
            flags={},
            parent=None,
        ),
        "v2": _frozen(
            2,
            label="v2 - speed-calibrated",
            notes="N13 envelope-clamped speed calibration; the default became 1.35x the "
            "corpus-fit pace. The old lab marked it as the default simulation baseline.",
            mouse="skilled",
            prior=_DEFAULT_PRIOR,
            namespace=LEGACY_NAMESPACE,
            modality_mix={"mouse": 1.0},
            flags={},
            parent="v1",
        ),
        "v3": _frozen(
            3,
            label="v3 - faster envelope",
            notes="The top of the speed envelope (1.6x).",
            mouse="fast",
            prior=_DEFAULT_PRIOR,
            namespace=LEGACY_NAMESPACE,
            modality_mix={"mouse": 1.0},
            flags={},
            parent="v2",
        ),
        "v4": _frozen(
            4,
            label="v4 - multi-modality",
            notes="Device modality differentiation: mouse, trackpad (stroke segmentation, "
            "lift pause) and touch (ballistic touchdown). Mix weights are a v0 choice; "
            "the old lab let the operator pick one device per run.",
            mouse="skilled",
            prior=_DEFAULT_PRIOR,
            namespace=LEGACY_NAMESPACE,
            modality_mix=_ALL_DEVICES,
            flags={},
            parent="v2",
        ),
        "v5": _frozen(
            5,
            label="v5 - organic human kinematics (fixed persona)",
            notes="A single fixed persona vector at the 'natural' tier (0.80x). As a "
            "version it is a zero-width prior: every channel would get this one "
            "vector, so it is flagged linkable and must never go live.",
            mouse="natural",
            prior=_zero_width(_V5_VECTOR),
            namespace=_namespace_for(_zero_width(_V5_VECTOR)),
            modality_mix={"mouse": 1.0},
            flags={"linkable": True},
            parent="v4",
        ),
        "v6": _frozen(
            6,
            label="v6 - multi-device and cognitive gaze (fixed persona)",
            notes="A single fixed persona vector at the 'natural' tier, all three devices, "
            "entropy hesitation before reaches and reading drift over text fields. A "
            "zero-width prior: flagged linkable, must never go live.",
            mouse="natural",
            prior=_zero_width(_V6_VECTOR),
            namespace=_namespace_for(_zero_width(_V6_VECTOR)),
            modality_mix=_ALL_DEVICES,
            flags={"linkable": True, "hesitation": True, "text_area": True},
            parent="v5",
        ),
    }
)

#: Pinned canonical SHA-256 digests for frozen versions v1-v6.
FROZEN_DIGESTS: Mapping[str, str] = MappingProxyType(
    {
        "v1": "f6d9ed3083f3f27503766a937aa581b597d6d67f0ad5f7e9c044ca77b0718c78",
        "v2": "9ec67edaa18cb163cd36cff2633287c95d2242a42009b6b9d31bd8b75247b53d",
        "v3": "d8e19d71a640e8625a50f268f31345632303ed2c9e3c6224c40b6ddaf1d59804",
        "v4": "7b386ac4b1e4243ee20df818fbdf5a0639c20f70aac49c6eb72e3ab6c85ef7c5",
        "v5": "41e2b22b8e0059c11405d99ece28f4e5ea24de220155f05708d83558aadcc1fd",
        "v6": "38b13cb81a5b3ae7bbb5626e1849d2a89d2cb57102508d32e59273fed2481ef5",
    }
)


def verify_frozen(
    table: Mapping[str, VersionSpec], digests: Mapping[str, str]
) -> None:
    """Raise :class:`FrozenSpecTampered` unless every spec matches its pinned digest."""
    if list(table) != list(digests):
        raise FrozenSpecTampered(f"frozen ids {list(table)} != pinned ids {list(digests)}")
    bad = [k for k, spec in table.items() if spec.digest() != digests[k]]
    if bad:
        raise FrozenSpecTampered(
            f"frozen versions {bad} no longer match their pinned digests; a changed "
            f"version must be derived as a new version id, never edited in place"
        )


verify_frozen(FROZEN, FROZEN_DIGESTS)

#: All registered public benchmark versions (v1-v4 plus negative controls v5-v6).
VERSIONS: Mapping[str, VersionSpec] = MappingProxyType({**FROZEN})
