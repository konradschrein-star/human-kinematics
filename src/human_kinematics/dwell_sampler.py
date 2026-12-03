"""Cognitive Dwell & Think-Time Sampler.

Replaces flat uniform intervals (e.g. ``random.uniform(1.5, 3.2)``) with
statistically calibrated heavy-tailed Log-Normal distributions incorporating
Card-Moran-Newell Model Human Processor constraints, Hick-Hyman choice latency,
and psychomotor lapses.
"""

from __future__ import annotations

import random

from .persona import PersonaParams, persona_params
from .thinktime import ActionClass, sample_pause

__all__ = [
    "sample_cognitive_dwell",
]


def sample_cognitive_dwell(
    action: ActionClass | str = ActionClass.PAGE_WAIT,
    *,
    persona_id: str = "subject_01",
    min_floor: float | None = None,
    max_ceiling: float | None = None,
    latent_fatigue: float = 0.5,
    seed: int | None = None,
) -> float:
    """Sample a human cognitive pause in seconds.

    Args:
        action: Semantic action class (e.g. ``ActionClass.PAGE_WAIT``, ``DECIDE``, ``CLICK_SIMPLE``).
        persona_id: Identifier of simulated subject (calibrates skill and pace).
        min_floor: Optional absolute minimum duration floor.
        max_ceiling: Optional absolute maximum duration ceiling.
        latent_fatigue: Latent fatigue/arousal state in ``[0.0, 1.0]`` (0=alert, 1=fatigued).
        seed: Optional RNG seed for deterministic reproduction.

    Returns:
        Duration in seconds sampled from a heavy-tailed log-normal distribution.
    """
    if isinstance(action, str):
        try:
            action_cls = ActionClass(action)
        except ValueError:
            clean_act = action.lower().strip()
            if "click" in clean_act:
                action_cls = ActionClass.CLICK_SIMPLE
            elif "submit" in clean_act or "confirm" in clean_act or "consequential" in clean_act:
                action_cls = ActionClass.CLICK_CONSEQUENTIAL
            elif "type" in clean_act:
                action_cls = ActionClass.TYPE_LONG if "long" in clean_act else ActionClass.TYPE_SHORT
            elif "dropdown" in clean_act or "select" in clean_act:
                action_cls = ActionClass.DROPDOWN
            elif "read" in clean_act or "dwell" in clean_act:
                action_cls = ActionClass.READ
            elif "verify" in clean_act or "check" in clean_act:
                action_cls = ActionClass.VERIFY
            else:
                action_cls = ActionClass.PAGE_WAIT
    else:
        action_cls = action

    try:
        persona: PersonaParams = persona_params(persona_id)
    except Exception:
        persona = persona_params("default_subject")
    rng = random.Random(seed) if seed is not None else random.Random()
    dwell_s = sample_pause(action_cls, persona, latent=latent_fatigue, rng=rng)

    if min_floor is not None:
        dwell_s = max(min_floor, dwell_s)
    if max_ceiling is not None:
        dwell_s = min(max_ceiling, dwell_s)

    return float(dwell_s)
