"""Core mathematical, biomechanical, and version-spec tests for human_kinematics."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from human_kinematics import (
    FROZEN,
    FROZEN_DIGESTS,
    VERSIONS,
    ActionClass,
    InputDevice,
    MotorParams,
    cohort_min_distance,
    committed_text,
    derive,
    dfa_alpha,
    diff,
    double_click_plan,
    dwell_series,
    fleet_personas,
    generate_path,
    iki_series,
    is_on_round_ms_grid,
    lint,
    live_eligible,
    pause_series,
    persona_params,
    power_law_beta,
    press_dwell,
    quantization_ok,
    resolve_persona,
    rollover_rate,
    run_classifier_panel,
    sample_cognitive_dwell,
    spectral_slope,
    timmer_koenig,
    to_device_stream,
    type_plan,
    validate_population,
    validate_windmouse,
    verify_frozen,
)
from human_kinematics.benchmark import _ols_r2, simulate_single_reach
from human_kinematics.motor_env import EPP_CURVE
from human_kinematics.version_spec import FLAG_DEFAULTS


def test_frozen_versions_and_digests_intact() -> None:
    assert list(FROZEN.keys()) == ["v1", "v2", "v3", "v4", "v5", "v6"]
    assert list(VERSIONS.keys()) == ["v1", "v2", "v3", "v4", "v5", "v6"]
    verify_frozen(FROZEN, FROZEN_DIGESTS)

    # v1-v4 are non-linkable and eligible; v5-v6 are historical fixed-vector negative controls.
    for vid in ("v1", "v2", "v3", "v4"):
        assert live_eligible(FROZEN[vid]) is True
        assert FROZEN[vid].flags["linkable"] is False
    for vid in ("v5", "v6"):
        assert live_eligible(FROZEN[vid]) is False
        assert FROZEN[vid].flags["linkable"] is True
        codes = {f.code for f in lint(FROZEN[vid])}
        assert "linkable_flag" in codes
        assert "narrow_prior" in codes

    # Only the 6 core flags exist.
    assert set(FLAG_DEFAULTS.keys()) == {
        "hesitation",
        "text_area",
        "target_width",
        "think_time",
        "linkable",
        "historical",
    }

    # Derive & diff round-trip cleanly.
    custom = derive(
        FROZEN["v4"],
        id="v99",
        n=99,
        motor={"arc_jitter": 0.20},
        flags={"hesitation": True},
        code_sha="deadbeef",
        label="test derived",
    )
    changes = diff(FROZEN["v4"], custom)
    assert "motor.arc_jitter" in changes
    assert "flags.hesitation" in changes
    assert live_eligible(custom) is True


def test_pink_noise_generators_have_1_over_f_spectrum() -> None:
    series = timmer_koenig(2048, beta=1.0, seed=42)
    beta = spectral_slope(series)
    alpha = dfa_alpha(series)
    assert 0.70 <= beta <= 1.30
    assert 0.80 <= alpha <= 1.15
    # Deterministic replay.
    assert series == timmer_koenig(2048, beta=1.0, seed=42)


def test_sigma_lognormal_trajectory_invariants() -> None:
    motor = MotorParams(persona_seed=12345, arc_bias=0.06, tremor_amp=0.9)
    path1 = generate_path(100.0, 500.0, 820.0, 220.0, params=motor, seed=42, target_width=36.0)
    path2 = generate_path(100.0, 500.0, 820.0, 220.0, params=motor, seed=42, target_width=36.0)
    assert path1 == path2
    assert len(path1) > 25

    # Endpoints preserved exactly; timestamps strictly non-decreasing.
    assert path1[0][:2] == pytest.approx((100.0, 500.0))
    assert path1[-1][:2] == pytest.approx((820.0, 220.0))
    ts = [p[2] for p in path1]
    assert ts[0] == 0.0
    assert all(ts[i + 1] > ts[i] for i in range(len(ts) - 1))

    # 2/3 power law: tangential speed slows through curvature (negative beta).
    beta = power_law_beta(path1)
    assert math.isfinite(beta)
    assert -0.95 <= beta <= -0.05

    # Trackpad and touch modalities execute cleanly.
    tp = generate_path(
        50.0, 200.0, 720.0, 340.0,
        params=MotorParams(persona_seed=7, device=InputDevice.TRACKPAD),
        seed=9,
    )
    assert len(tp) > 30
    tc = generate_path(
        50.0, 200.0, 420.0, 340.0,
        params=MotorParams(persona_seed=7, device=InputDevice.TOUCH),
        seed=9,
    )
    assert len(tc) == 3


def test_fitts_law_r2_exceeds_threshold() -> None:
    conditions = [(d, w) for d in (180.0, 480.0, 900.0) for w in (12.0, 36.0, 120.0)]
    ids: list[float] = []
    mean_mts: list[float] = []
    for ci, (dist, width) in enumerate(conditions):
        durs = []
        for k in range(6):
            sim = simulate_single_reach(
                "sigma_lognormal_v4",
                (120.0, 320.0),
                (120.0 + dist, 320.0),
                persona_id=f"fitts-subject-{k:02d}",
                version="v4",
                seed=700 + ci * 29 + k * 13,
                poll_hz=500.0,
                target_width=width,
            )
            durs.append(float(sim["metrics"]["duration_s"]))
        ids.append(math.log2(dist / width + 1.0))
        mean_mts.append(float(np.mean(durs)))

    r2 = _ols_r2(np.asarray(ids), np.asarray(mean_mts))
    assert r2 > 0.70, f"expected Fitts's Law R^2 > 0.70, got {r2:.3f}"


def test_device_stream_quantization_epp_and_coalescing() -> None:
    # EPP gain is unity at low velocity and strictly increases at high speed.
    assert EPP_CURVE(0.1) == pytest.approx(1.0)
    assert EPP_CURVE(5.0) > EPP_CURVE(1.0) >= 1.0

    persona = resolve_persona("v4", "subject_device_01")
    ideal = generate_path(120.0, 400.0, 760.0, 180.0, params=MotorParams(persona_seed=99), seed=55)
    raw = to_device_stream(ideal, params=persona, seed=55, poll_hz=500.0, observe=False)
    obs = to_device_stream(ideal, params=persona, seed=55, poll_hz=500.0, observe=True)

    assert quantization_ok(raw)
    assert quantization_ok(obs)
    assert not is_on_round_ms_grid(raw)
    assert len(raw) > len(obs) >= 3


def test_keystroke_committed_text_and_1f_cadence() -> None:
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs and test keystroke dynamics carefully!"
    )
    for idx in range(5):
        p = resolve_persona("v4", f"typist_{idx:02d}")
        plan = type_plan(text, params=p, seed=100 + idx)
        assert committed_text(plan) == text
        dwells = dwell_series(plan)
        ikis = iki_series(plan)
        assert all(39.9 <= d <= 200.1 for d in dwells)
        assert len(ikis) == len(plan) - 1
        assert all(i >= 19.9 for i in ikis)

    # Longer sequence verifies 1/f DFA alpha and key rollover.
    long_text = (text + " ") * 4
    fast = persona_params("fast_subject_01")
    plan_long = type_plan(long_text, params=fast, seed=42)
    assert committed_text(plan_long) == long_text
    alpha = dfa_alpha(iki_series(plan_long))
    assert 0.60 <= alpha <= 1.10
    assert rollover_rate(plan_long) >= 0.0


def test_population_non_linkability() -> None:
    ids = [f"cohort-subject-{i:02d}" for i in range(8)]
    dist_v4 = cohort_min_distance("v4", ids)
    dist_v5 = cohort_min_distance("v5", ids)
    assert dist_v4 > 0.20
    assert dist_v5 == pytest.approx(0.0)

    # Legacy fixed-vector ids are rejected by resolve_persona.
    with pytest.raises(ValueError):
        resolve_persona("v4", "v5")
    with pytest.raises(ValueError):
        resolve_persona("v4", "v6")

    # fleet_personas enforces explicit minimum pairwise trait distance.
    cohort = fleet_personas(ids, min_distance=0.25)
    assert len(cohort) == len(ids)


def test_thinktime_dwell_and_pre_click_helpers() -> None:
    p = resolve_persona("v4", "subject_01")
    d = sample_cognitive_dwell(ActionClass.DECIDE, persona_id="subject_01", seed=42)
    assert 0.20 <= d <= 60.0

    actions = [ActionClass.CLICK_SIMPLE, ActionClass.READ, ActionClass.DECIDE, ActionClass.VERIFY] * 10
    pauses = pause_series(actions, p, seed=42)
    assert len(pauses) == len(actions)
    assert all(x > 0.0 for x in pauses)

    rng = random.Random(42)
    dwell = press_dwell(rng, persona=p, radius_px=3.0)
    assert 0.06 <= dwell.total_s <= 1.1
    h1, gap, h2 = double_click_plan(rng, persona=p)
    assert 0.04 <= h1 <= 0.16
    assert 0.055 <= gap <= 0.22
    assert 0.04 <= h2 <= 0.16


def test_validation_battery_and_pure_numpy_classifier_fallback() -> None:
    wm = validate_windmouse(seed=42)
    assert wm.overall_pass is False

    pop = validate_population([f"val-subject-{i:02d}" for i in range(3)], seed=42)
    assert pop.min_trait_distance > 0.20
    assert pop.windmouse_failed is True
    assert pop.mean_iki_dfa > 0.65

    # Verify classifier panel works cleanly with pure-NumPy fallback (no sklearn required).
    report = run_classifier_panel(
        "mouse",
        n_per_class=24,
        seed=7,
        human_source="proxy",
        n_splits=3,
        n_boot=40,
        use_sklearn=False,
    )
    assert report.n_per_class == 24
    assert len(report.results) == 3
    assert report.bot_sanity_pass is True
    assert "Classifier panel: mouse" in report.summary()
