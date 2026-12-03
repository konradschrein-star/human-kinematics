"""Keystroke dynamics plan generator (1/f IKI, dwell, rollover, typo bursts).

Synthesizes a deterministic list of physical key down/up timing events for a
string given a subject's 22-trait :class:`~human_kinematics.persona.PersonaParams`
and an integer seed. Pure math: no I/O, no OS calls, no global state.

Model (anchored to Dhakal et al. 2018: dwell 76.9 ms SD 22; DD 238.7 ms SD 112):

* **Dwell** (key hold) — right-skewed lognormal fit to ``(dwell_mean, dwell_sd)``,
  clipped to ``[40, 200]`` ms, driven by a blend of an independent pink series
  and the run's shared 1/f latent for realistic weak IKI<->dwell co-drift.
* **IKI** (down-to-down inter-key interval) — ``iki_base`` scaled by a skill
  speed factor, compressed bigram-class (same-finger slow, hand-alternation and
  common-bigram fast), boundary (word/sentence), and word-complexity multipliers,
  then modulated by the run's shared 1/f pink latent.
* **Rollover / negative flight** — with ``p = 0.25 + 0.45 * skill``, fast
  consecutive keys overlap so the next key goes down before the previous release.
* **Typo & backspace bursts** — at rate ``error_rate * (1 - skill)`` in three
  fully-corrected classes (adjacent-key neighbor, character transposition swap,
  and delayed-detection multi-backspace correction) so ``committed_text(plan)``
  always equals the input text exactly.
* **Progressive fatigue** — bounded, saturating per-character slowdown.

Hardware scancode references use standard US-QWERTY set-1 make codes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from .latent import latent_multiplier, latent_state
from .persona import PersonaParams

__all__ = [
    "KeyEvent",
    "US_SCANCODE",
    "BACKSPACE_SCANCODE",
    "type_plan",
    "dwell_series",
    "iki_series",
    "committed_text",
    "rollover_rate",
]

_ND = NormalDist(0.0, 1.0)

# ---------------------------------------------------------------------------
# US-QWERTY set-1 (XT make-code) scancodes
# ---------------------------------------------------------------------------

BACKSPACE_SCANCODE = 0x0E
_BACKSPACE_CHAR = "\b"

_BASE_SCANCODE: dict[str, int] = {
    "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A, "0": 0x0B,
    "-": 0x0C, "=": 0x0D,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14,
    "y": 0x15, "u": 0x16, "i": 0x17, "o": 0x18, "p": 0x19,
    "[": 0x1A, "]": 0x1B,
    "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21, "g": 0x22,
    "h": 0x23, "j": 0x24, "k": 0x25, "l": 0x26, ";": 0x27,
    "'": 0x28, "`": 0x29, "\\": 0x2B,
    "z": 0x2C, "x": 0x2D, "c": 0x2E, "v": 0x2F, "b": 0x30,
    "n": 0x31, "m": 0x32, ",": 0x33, ".": 0x34, "/": 0x35,
    " ": 0x39,
}

_SHIFTED_TO_BASE: dict[str, str] = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5",
    "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", ":": ";",
    '"': "'", "~": "`", "|": "\\", "<": ",", ">": ".", "?": "/",
}


def _build_scancode_map() -> dict[str, tuple[int, bool]]:
    m: dict[str, tuple[int, bool]] = {}
    for ch, sc in _BASE_SCANCODE.items():
        m[ch] = (sc, False)
    for ch in "abcdefghijklmnopqrstuvwxyz":
        m[ch.upper()] = (_BASE_SCANCODE[ch], True)
    for ch, base in _SHIFTED_TO_BASE.items():
        m[ch] = (_BASE_SCANCODE[base], True)
    return m


#: Printable ASCII char -> ``(set1_scancode, needs_shift)`` on US-QWERTY set 1.
US_SCANCODE: dict[str, tuple[int, bool]] = _build_scancode_map()


def _base_char(ch: str) -> str | None:
    """The unshifted base key for ``ch`` (e.g. ``'A' -> 'a'``), or ``None``."""
    if ch in _BASE_SCANCODE:
        return ch
    low = ch.lower()
    if low in _BASE_SCANCODE and low.isalpha():
        return low
    if ch in _SHIFTED_TO_BASE:
        return _SHIFTED_TO_BASE[ch]
    return None


# ---------------------------------------------------------------------------
# Touch-typing finger assignment (hand, finger) per base key
# ---------------------------------------------------------------------------

def _finger_map() -> dict[str, tuple[str, str]]:
    groups: dict[tuple[str, str], str] = {
        ("L", "pinky"): "1qaz`",
        ("L", "ring"): "2wsx",
        ("L", "middle"): "3edc",
        ("L", "index"): "45rfvtgb",
        ("R", "index"): "67yhnujm",
        ("R", "middle"): "8ik,",
        ("R", "ring"): "9ol.",
        ("R", "pinky"): "0p;'/[]\\-=",
    }
    out: dict[str, tuple[str, str]] = {}
    for finger, keys in groups.items():
        for k in keys:
            out[k] = finger
    return out


_FINGER: dict[str, tuple[str, str]] = _finger_map()

_COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es",
    "or", "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng",
    "se", "ha", "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri",
    "ro", "ic", "ne", "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si",
    "om", "ur", "ca", "el", "ta", "la", "ns", "di", "fo", "ho", "pe",
}

_ROWS = ("1234567890-=", "qwertyuiop[]", "asdfghjkl;'", "zxcvbnm,./")

# ---------------------------------------------------------------------------
# Calibrated timing constants
# ---------------------------------------------------------------------------

_DWELL_MIN, _DWELL_MAX = 40.0, 200.0        # ms hard clip on key hold
_IKI_MIN = 20.0                             # ms floor on any inter-key interval

_IKI_LATENT_GAIN = 0.62
_PERT_COMPRESS = 0.34

_DWELL_LATENT_GAIN_MIN = 0.24
_DWELL_LATENT_GAIN_CAP = 0.34

_DWELL_SHARED_W = 0.38
_DWELL_INDEP_W = 0.80
_DWELL_INDEP_SEED_XOR = 0x0DD_D3E1

_DWELL_WHITE_W = 0.62
_DWELL_WHITE_SEED_XOR = 0x0DD_3417

# Bigram-class multipliers on base IKI (applied compressed)
_MULT_SAME_FINGER = 2.0
_MULT_COMMON = 0.72
_MULT_ALTERNATION = 0.85
_MULT_ROLL = 1.0

# Boundary pause multipliers keyed on the previous character
_MULT_WORD = 1.6
_MULT_SENTENCE = 2.6

_SKILL_SPEEDUP = 0.45

# Rollover (negative-flight) control
_ROLLOVER_BASE, _ROLLOVER_SKILL = 0.25, 0.45
_ROLLOVER_MAX_IKI = 110.0
_OVERLAP_MEDIAN = 12.0

# Error correction burst
_ERROR_BASE_RATE = 1.0
_ERROR_PAUSE_MS = 300.0
_BACKSPACE_BURST_MS = 160.0

_BOUNDARY_WORD = " "
_BOUNDARY_SENTENCE = ".?!"

# Progressive saturating fatigue drift
_FATIGUE_RATE_BASE = 0.00035
_FATIGUE_RATE_SKILL_SPAN = 0.00035
_FATIGUE_TAU = 260.0
_FATIGUE_DWELL_FRAC = 0.30

# Word-complexity multipliers
_WORD_COMMON_MULT = 0.62
_WORD_LONG_SPAN = 0.30
_WORD_NONALPHA_SPAN = 0.25
_WORD_MULT_MAX = 1.35
_WORD_COMMON_MAXLEN = 5
_WORD_LONG_REF = 6.0

_COMMON_WORDS = frozenset({
    "the", "a", "an", "to", "of", "and", "in", "is", "it", "you", "that", "he",
    "was", "for", "on", "are", "as", "with", "his", "they", "i", "at", "be",
    "this", "have", "from", "or", "one", "had", "by", "but", "not", "what",
    "all", "we", "when", "your", "can", "said", "there", "use", "each", "she",
    "do", "how", "if", "will", "up", "out", "so", "no", "my", "me", "us",
    "him", "her", "them", "who", "get", "go", "see", "our", "now", "day", "man",
})

# Error class probabilities
_ERR_NEIGHBOR_P = 0.60
_ERR_SWAP_P = 0.20
_DELAYED_MAX_CONTINUE = 2


# ---------------------------------------------------------------------------
# Public data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KeyEvent:
    """One simulated physical key press: scancode down at ``down_t``, up at ``up_t``.

    Times are in seconds from the start of the typing sequence. ``is_error``
    marks an unintended typo; ``is_backspace`` marks a corrective backspace.
    Applying backspaces via :func:`committed_text` recovers the exact input text.
    """

    scancode: int
    char: str
    down_t: float
    up_t: float
    is_error: bool
    is_backspace: bool


# ---------------------------------------------------------------------------
# Bigram, boundary, adjacency, and word-complexity helpers
# ---------------------------------------------------------------------------

def _bigram_mult(prev_ch: str, cur_ch: str) -> float:
    pb, cb = _base_char(prev_ch), _base_char(cur_ch)
    if pb is None or cb is None or pb == " " or cb == " ":
        return _MULT_ROLL
    fp, fc = _FINGER.get(pb), _FINGER.get(cb)
    if fp is not None and fc is not None and fp == fc:
        return _MULT_SAME_FINGER
    if pb + cb in _COMMON_BIGRAMS:
        return _MULT_COMMON
    if fp is not None and fc is not None and fp[0] != fc[0]:
        return _MULT_ALTERNATION
    return _MULT_ROLL


def _boundary_mult(prev_ch: str) -> float:
    if prev_ch == _BOUNDARY_WORD:
        return _MULT_WORD
    if prev_ch in _BOUNDARY_SENTENCE:
        return _MULT_SENTENCE
    return 1.0


def _adjacent_wrong_key(base_ch: str, rng: random.Random) -> str:
    """Pick a physically adjacent same-row neighbor key on US-QWERTY."""
    for row in _ROWS:
        idx = row.find(base_ch)
        if idx != -1:
            neighbours = []
            if idx > 0:
                neighbours.append(row[idx - 1])
            if idx < len(row) - 1:
                neighbours.append(row[idx + 1])
            neighbours = [n for n in neighbours if n != base_ch and n in US_SCANCODE]
            if neighbours:
                return rng.choice(neighbours)
    alt = rng.choice("asdfghjkl")
    return "q" if alt == base_ch else alt


def _word_complexity_mult(word: str) -> float:
    """Per-word IKI multiplier from word length, non-alpha density, and common words."""
    length = len(word)
    if length == 0:
        return 1.0
    core = word.strip(".,!?;:'\"()-_/`~").lower()
    nonalpha = sum(1 for c in word if not c.isalpha())
    density = nonalpha / length
    if core and core in _COMMON_WORDS and len(core) <= _WORD_COMMON_MAXLEN:
        return _WORD_COMMON_MULT
    length_term = min(1.0, max(0.0, (length - _WORD_COMMON_MAXLEN) / _WORD_LONG_REF))
    raw = 1.0 + _WORD_LONG_SPAN * length_term + _WORD_NONALPHA_SPAN * density
    return min(_WORD_MULT_MAX, raw)


def _word_mults(text: str) -> list[float]:
    """Per-character word-complexity multiplier aligned to ``text`` indices."""
    mults = [1.0] * len(text)
    i, n = 0, len(text)
    while i < n:
        if text[i] == " ":
            i += 1
            continue
        j = i
        while j < n and text[j] != " ":
            j += 1
        m = _word_complexity_mult(text[i:j])
        for k in range(i, j):
            mults[k] = m
        i = j
    return mults


def _pick_error_type(r: float, can_swap: bool, can_delay: bool) -> str:
    """Select an error class deterministically from a uniform draw ``r``."""
    if r < _ERR_NEIGHBOR_P:
        return "neighbor"
    if r < _ERR_NEIGHBOR_P + _ERR_SWAP_P:
        return "swap" if can_swap else "neighbor"
    return "delayed" if can_delay else "neighbor"


@dataclass
class _Slot:
    char: str
    is_error: bool
    is_backspace: bool
    word_mult: float = 1.0


def _require_key(ch: str) -> None:
    if ch not in US_SCANCODE:
        raise ValueError(f"character {ch!r} is not in the US-QWERTY set-1 map")


def _resolve_slots(
    text: str, p_err: float, rng: random.Random, *, strict: bool = True
) -> list[_Slot]:
    """Expand ``text`` into physical key slots with fully corrected typos."""
    wm = _word_mults(text)
    slots: list[_Slot] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not strict and ch not in US_SCANCODE:
            slots.append(_Slot(ch, False, False, wm[i]))
            i += 1
            continue
        _require_key(ch)
        if not (p_err > 0.0 and rng.random() < p_err):
            slots.append(_Slot(ch, False, False, wm[i]))
            i += 1
            continue

        can_swap = (
            i + 1 < n
            and text[i + 1] not in (" ",)
            and ch != " "
            and text[i + 1] in US_SCANCODE
        )
        can_delay = i + 1 < n and (strict or text[i + 1] in US_SCANCODE)
        etype = _pick_error_type(rng.random(), can_swap, can_delay)

        if etype == "swap":
            ch2 = text[i + 1]
            _require_key(ch2)
            slots.append(_Slot(ch2, True, False, wm[i + 1]))
            slots.append(_Slot(ch, True, False, wm[i]))
            slots.append(_Slot(_BACKSPACE_CHAR, False, True))
            slots.append(_Slot(_BACKSPACE_CHAR, False, True))
            slots.append(_Slot(ch, False, False, wm[i]))
            slots.append(_Slot(ch2, False, False, wm[i + 1]))
            i += 2
        elif etype == "delayed":
            base = _base_char(ch) or ch
            wrong = _adjacent_wrong_key(base, rng)
            k = rng.randint(1, min(_DELAYED_MAX_CONTINUE, n - (i + 1)))
            if not strict:
                while k > 1 and any(text[i + c] not in US_SCANCODE for c in range(1, k + 1)):
                    k -= 1
            for c in range(1, k + 1):
                _require_key(text[i + c])
            slots.append(_Slot(wrong, True, False, wm[i]))
            for c in range(1, k + 1):
                slots.append(_Slot(text[i + c], False, False, wm[i + c]))
            for _ in range(k + 1):
                slots.append(_Slot(_BACKSPACE_CHAR, False, True))
            for c in range(0, k + 1):
                slots.append(_Slot(text[i + c], False, False, wm[i + c]))
            i += k + 1
        else:  # neighbor
            base = _base_char(ch) or ch
            wrong = _adjacent_wrong_key(base, rng)
            slots.append(_Slot(wrong, True, False, wm[i]))
            slots.append(_Slot(_BACKSPACE_CHAR, False, True))
            slots.append(_Slot(ch, False, False, wm[i]))
            i += 1
    return slots


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def type_plan(
    text: str, *, params: PersonaParams, seed: int, strict: bool = True
) -> list[KeyEvent]:
    """Compute a deterministic physical key-event timing plan for ``text``.

    Same ``(text, params, seed)`` produces an identical sequence. Raises
    :class:`ValueError` on unsupported characters when ``strict=True``.
    """
    if text == "":
        return []

    skill = params.skill
    p_err = params.error_rate * (1.0 - skill) * _ERROR_BASE_RATE
    p_roll = _ROLLOVER_BASE + _ROLLOVER_SKILL * skill
    speed = 1.0 - _SKILL_SPEEDUP * skill

    rng_err = random.Random(seed ^ 0x5EED_0001)
    rng_roll = random.Random(seed ^ 0x5EED_0002)
    rng_over = random.Random(seed ^ 0x5EED_0003)

    slots = _resolve_slots(text, p_err, rng_err, strict=strict)
    n = len(slots)

    fatigue_rate = getattr(params, "fatigue_rate", None)
    if fatigue_rate is None:
        fatigue_rate = _FATIGUE_RATE_BASE + _FATIGUE_RATE_SKILL_SPAN * (1.0 - skill)
    fatigue_rate = max(0.0, float(fatigue_rate))
    fatigue_amp = fatigue_rate * _FATIGUE_TAU
    _idx = np.arange(n, dtype=float)
    fatigue = (1.0 + fatigue_amp * (1.0 - np.exp(-_idx / _FATIGUE_TAU))).tolist()

    d_sigma_persona = math.sqrt(math.log(1.0 + (params.dwell_sd / params.dwell_mean) ** 2))
    d_sigma = min(_DWELL_LATENT_GAIN_CAP, max(_DWELL_LATENT_GAIN_MIN, d_sigma_persona))
    s_shared = np.asarray(
        latent_state(n, alpha_target=params.alpha_target, seed=seed), dtype=float
    )
    s_indep = np.asarray(
        latent_state(
            n, alpha_target=params.alpha_target, seed=seed ^ _DWELL_INDEP_SEED_XOR
        ),
        dtype=float,
    )
    blended = _DWELL_SHARED_W * s_shared + _DWELL_INDEP_W * s_indep
    bsd = float(blended.std())
    if bsd > 0.0:
        blended = blended / bsd
    m = np.exp(d_sigma * blended)
    mean = float(m.mean())
    if mean > 0.0:
        m = m / mean

    dwell = [
        min(
            _DWELL_MAX,
            max(
                _DWELL_MIN,
                params.dwell_mean * mi * (1.0 + _FATIGUE_DWELL_FRAC * (fatigue[i] - 1.0)),
            ),
        )
        for i, mi in enumerate(m.tolist())
    ]

    iki_pink = latent_multiplier(
        n, alpha_target=params.alpha_target, seed=seed, gain=_IKI_LATENT_GAIN
    )

    down = [0.0] * n
    up = [0.0] * n
    up[0] = dwell[0]
    for i in range(1, n):
        cur, prev = slots[i], slots[i - 1]
        if cur.is_backspace:
            base = _BACKSPACE_BURST_MS if prev.is_backspace else _ERROR_PAUSE_MS
        elif prev.is_backspace:
            base = _BACKSPACE_BURST_MS
        else:
            word_factor = (
                cur.word_mult
                if prev.char != _BOUNDARY_WORD and prev.char not in _BOUNDARY_SENTENCE
                else 1.0
            )
            pert = (
                _bigram_mult(prev.char, cur.char)
                * _boundary_mult(prev.char)
                * word_factor
            ) ** _PERT_COMPRESS
            base = params.iki_base * speed * pert * fatigue[i]
        iki = max(_IKI_MIN, base * iki_pink[i])
        down[i] = down[i - 1] + iki
        up[i] = down[i] + dwell[i]

    # Rollover: force a fast key to overlap the previous key's release.
    for i in range(1, n):
        iki = down[i] - down[i - 1]
        if iki < _ROLLOVER_MAX_IKI and rng_roll.random() < p_roll:
            overlap = _OVERLAP_MEDIAN * math.exp(0.3 * _ND.inv_cdf(rng_over.random()))
            target_up = down[i] + overlap
            new_dwell = target_up - down[i - 1]
            if target_up > up[i - 1] and new_dwell <= _DWELL_MAX:
                up[i - 1] = target_up

    plan: list[KeyEvent] = []
    for i, s in enumerate(slots):
        if s.is_backspace:
            sc = BACKSPACE_SCANCODE
        else:
            sc = US_SCANCODE.get(s.char, (0, False))[0]
        plan.append(
            KeyEvent(
                scancode=sc,
                char=s.char,
                down_t=down[i] / 1000.0,
                up_t=up[i] / 1000.0,
                is_error=s.is_error,
                is_backspace=s.is_backspace,
            )
        )
    return plan


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def dwell_series(plan: list[KeyEvent]) -> list[float]:
    """Per-key hold times in milliseconds."""
    return [(e.up_t - e.down_t) * 1000.0 for e in plan]


def iki_series(plan: list[KeyEvent]) -> list[float]:
    """Down-to-down inter-key intervals (ms); length ``len(plan) - 1``."""
    return [(plan[i].down_t - plan[i - 1].down_t) * 1000.0 for i in range(1, len(plan))]


def committed_text(plan: list[KeyEvent]) -> str:
    """Text committed once backspaces are applied."""
    buf: list[str] = []
    for e in plan:
        if e.is_backspace:
            if buf:
                buf.pop()
        else:
            buf.append(e.char)
    return "".join(buf)


def rollover_rate(plan: list[KeyEvent]) -> float:
    """Fraction of adjacent key pairs with negative flight (key rollover overlap)."""
    if len(plan) < 2:
        return 0.0
    overlaps = sum(1 for i in range(1, len(plan)) if plan[i].down_t < plan[i - 1].up_t)
    return overlaps / (len(plan) - 1)
