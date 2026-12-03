"""Biomechanical trajectory grader ("Roast My Trajectory") for pointer traces.

Parses external pointer trajectories from JSON or CSV (auto-detecting seconds vs.
milliseconds), evaluates six physiological neuromotor criteria against the real
``human-kinematics`` engine metrics, and produces a weighted 0-100 score, verdict,
and actionable diagnostic findings explaining what betrays a synthetic script.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .benchmark import MODELS, reach_metrics, simulate_single_reach, sliding_window_velocity
from .motor_env import is_on_round_ms_grid, poll_interval_hz
from .panel_features import as_trajectory, resample_uniform
from .sigma_lognormal import _movavg, _radius

__all__ = [
    "DEMO_START",
    "DEMO_END",
    "DEMO_TARGET_WIDTH",
    "MIN_TRACE_POINTS",
    "CHECK_WEIGHTS",
    "parse_trace_payload",
    "load_trace_file",
    "grade_trajectory",
    "grade_demo_comparison",
    "format_grade_report",
    "format_demo_comparison",
]

DEMO_START: tuple[float, float] = (120.0, 220.0)
DEMO_END: tuple[float, float] = (720.0, 410.0)
DEMO_TARGET_WIDTH: float = 40.0

MIN_TRACE_POINTS: int = 5
_VEL_WINDOW_S: float = 0.025

CHECK_WEIGHTS: dict[str, float] = {
    "asymmetric_bell": 0.24,
    "non_linear_path": 0.18,
    "velocity_variance": 0.16,
    "curvature_band": 0.14,
    "physiological_tremor": 0.14,
    "hid_polling_density": 0.14,
}

_TIME_FIELDS_MS: frozenset[str] = frozenset({"t_ms", "time_ms", "timestamp_ms", "ms"})
_TIME_FIELDS_GENERIC: tuple[str, ...] = ("t", "t_s", "time", "time_s", "timestamp", "ts")
_ALL_TIME_FIELDS: tuple[str, ...] = ("t", "t_ms", "t_s", "time", "time_ms", "time_s", "timestamp", "timestamp_ms", "ts", "ms")
_CONTAINER_FIELDS: tuple[str, ...] = ("points", "samples", "trace", "trajectory", "coalesced")


# --------------------------------------------------------------------------- #
# Trace parsing & normalization
# --------------------------------------------------------------------------- #
def _to_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"invalid numeric value for {label}: {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid numeric value for {label}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"non-finite value for {label}: {value!r}")
    return out


def _normalize_trace(
    rows: list[tuple[float, float, float]],
    *,
    explicit_ms: bool = False,
) -> list[tuple[float, float, float]]:
    if len(rows) < MIN_TRACE_POINTS:
        raise ValueError(
            f"trajectory too short: got {len(rows)} points, need at least {MIN_TRACE_POINTS}"
        )

    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("trajectory must contain (x, y, t) triples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("trajectory contains NaN or infinite coordinates/timestamps")

    ts = arr[:, 2] - float(arr[0, 2])
    dts = np.diff(ts)
    if np.any(dts < -1e-9):
        raise ValueError("trajectory timestamps must be non-decreasing")

    total_dur = float(ts[-1])
    if total_dur <= 1e-9:
        raise ValueError("trajectory has zero total duration")

    max_dt = float(np.max(dts)) if dts.size else 0.0
    if explicit_ms or max_dt > 2.0 or total_dur > 20.0:
        ts = ts / 1000.0

    if float(ts[-1]) <= 1e-9:
        raise ValueError("trajectory has zero total duration after unit normalization")

    return [
        (float(arr[i, 0]), float(arr[i, 1]), float(ts[i]))
        for i in range(len(arr))
    ]


def _extract_json_rows(payload: Any) -> tuple[list[tuple[float, float, float]], bool]:
    items: Any = payload
    if isinstance(payload, Mapping):
        found = None
        for field_name in _CONTAINER_FIELDS:
            if field_name in payload:
                found = payload[field_name]
                break
        if found is None:
            raise ValueError(
                f"JSON object must contain one of {list(_CONTAINER_FIELDS)}"
            )
        items = found

    if not isinstance(items, list):
        raise ValueError("JSON trace payload must be a list of points or an object with a points list")

    rows: list[tuple[float, float, float]] = []
    explicit_ms = False
    for idx, item in enumerate(items):
        if isinstance(item, Mapping):
            lower_map = {str(k).strip().lower(): v for k, v in item.items()}
            if "x" not in lower_map or "y" not in lower_map:
                raise ValueError(f"point {idx} missing 'x' or 'y' field")
            time_field = None
            for candidate in _ALL_TIME_FIELDS:
                if candidate in lower_map:
                    time_field = candidate
                    break
            if time_field is None:
                raise ValueError(f"point {idx} missing timestamp field ('t' or 't_ms')")
            if time_field in _TIME_FIELDS_MS:
                explicit_ms = True
            x = _to_finite_float(lower_map["x"], f"points[{idx}].x")
            y = _to_finite_float(lower_map["y"], f"points[{idx}].y")
            t = _to_finite_float(lower_map[time_field], f"points[{idx}].{time_field}")
            rows.append((x, y, t))
        elif isinstance(item, (list, tuple)):
            if len(item) < 3:
                raise ValueError(f"point {idx} must have at least 3 elements [x, y, t]")
            x = _to_finite_float(item[0], f"points[{idx}][0]")
            y = _to_finite_float(item[1], f"points[{idx}][1]")
            t = _to_finite_float(item[2], f"points[{idx}][2]")
            rows.append((x, y, t))
        else:
            raise ValueError(f"unsupported point entry at index {idx}: {type(item).__name__}")

    return rows, explicit_ms


def _try_parse_numeric_triplet(cells: list[str]) -> tuple[float, float, float] | None:
    if len(cells) < 3:
        return None
    try:
        x = _to_finite_float(cells[0].strip(), "x")
        y = _to_finite_float(cells[1].strip(), "y")
        t = _to_finite_float(cells[2].strip(), "t")
    except ValueError:
        return None
    return (x, y, t)


def _extract_csv_rows(raw_text: str) -> tuple[list[tuple[float, float, float]], bool]:
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("empty CSV trace payload")

    sample_line = lines[0]
    if "," in sample_line:
        delimiter = ","
    elif "\t" in sample_line:
        delimiter = "\t"
    elif ";" in sample_line:
        delimiter = ";"
    else:
        delimiter = ","

    reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    parsed_lines = [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]
    if not parsed_lines:
        raise ValueError("no rows found in CSV trace payload")

    first_row = parsed_lines[0]
    first_triplet = _try_parse_numeric_triplet(first_row)

    x_idx, y_idx, t_idx = 0, 1, 2
    explicit_ms = False
    start_row = 0

    if first_triplet is None:
        headers = [h.lower() for h in first_row]
        if "x" not in headers or "y" not in headers:
            raise ValueError(
                f"CSV header must contain 'x', 'y', and a time column ('t' or 't_ms'), got {first_row!r}"
            )
        x_idx = headers.index("x")
        y_idx = headers.index("y")
        t_col_idx: int | None = None
        for candidate in _ALL_TIME_FIELDS:
            if candidate in headers:
                t_col_idx = headers.index(candidate)
                if candidate in _TIME_FIELDS_MS:
                    explicit_ms = True
                break
        if t_col_idx is None:
            raise ValueError(
                f"CSV header missing time column ('t' or 't_ms'), got {first_row!r}"
            )
        t_idx = t_col_idx
        start_row = 1

    rows: list[tuple[float, float, float]] = []
    need_cols = max(x_idx, y_idx, t_idx) + 1
    for line_no, cells in enumerate(parsed_lines[start_row:], start=start_row + 1):
        if len(cells) < need_cols:
            raise ValueError(
                f"CSV row {line_no} has {len(cells)} columns, expected at least {need_cols}"
            )
        x = _to_finite_float(cells[x_idx], f"row {line_no} x")
        y = _to_finite_float(cells[y_idx], f"row {line_no} y")
        t = _to_finite_float(cells[t_idx], f"row {line_no} t")
        rows.append((x, y, t))

    return rows, explicit_ms


def parse_trace_payload(
    raw_text: str,
    *,
    suffix: str = ".json",
) -> list[tuple[float, float, float]]:
    """Parse a JSON or CSV pointer trace string into normalized ``(x, y, t_s)`` tuples.

    Supports:
      * JSON arrays ``[[x, y, t], ...]`` or ``[{"x": ..., "y": ..., "t": ...}, ...]``
      * JSON objects ``{"points": [...]}`` (including ``human-kinematics simulate --json``)
      * CSV with or without header (``x,y,t`` or ``x,y,t_ms``)

    Millisecond timestamps are automatically detected (explicit ``t_ms`` column or
    ``max_dt > 2.0`` / total duration ``> 20.0``) and normalized to seconds
    starting at ``t = 0.0``.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("trace payload is empty")

    stripped = raw_text.lstrip()
    ext = str(suffix or "").strip().lower()

    is_json = ext == ".json" or (ext != ".csv" and stripped.startswith(("{", "[")))
    if is_json:
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed JSON trace payload: {exc.msg}") from exc
        rows, explicit_ms = _extract_json_rows(payload)
    else:
        rows, explicit_ms = _extract_csv_rows(stripped)

    return _normalize_trace(rows, explicit_ms=explicit_ms)


def load_trace_file(path: Path | str) -> list[tuple[float, float, float]]:
    """Load and parse a JSON or CSV pointer trajectory file from disk."""
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8")
    return parse_trace_payload(raw_text, suffix=file_path.suffix)


# --------------------------------------------------------------------------- #
# Biomechanical grading helpers
# --------------------------------------------------------------------------- #
def _band_score(value: float, lo: float, hi: float, margin: float) -> float:
    if lo <= value <= hi:
        return 1.0
    dist = lo - value if value < lo else value - hi
    return float(max(0.0, 1.0 - dist / max(margin, 1e-9)))


def _compute_power_law_r(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    *,
    max_perp_dev_px: float,
) -> float:
    """Pearson correlation between log-speed and log-curvature (Two-Thirds Power Law)."""
    if len(ts) < 8 or max_perp_dev_px < 0.25:
        return 0.0
    traj = as_trajectory(np.column_stack([xs, ys, ts]))
    rs = resample_uniform(traj, fs=100.0)
    if len(rs) < 10:
        return 0.0
    rx, ry, rt = rs[:, 0], rs[:, 1], rs[:, 2]
    w = min(7, max(3, len(rx) // 4))
    sx = _movavg(rx, w)
    sy = _movavg(ry, w)
    vel = sliding_window_velocity(sx, sy, rt, window_s=_VEL_WINDOW_S)
    rad = _radius(np.column_stack([sx, sy]))
    curv = 1.0 / rad
    interior = np.zeros(len(rx), dtype=bool)
    interior[2:-2] = True
    valid = interior & (vel > 10.0) & (rad < 5.0e5) & (curv > 1e-6)
    if int(np.sum(valid)) < 6:
        return 0.0
    lv = np.log(vel[valid])
    lc = np.log(curv[valid])
    if float(np.std(lv)) < 1e-9 or float(np.std(lc)) < 1e-9:
        return 0.0
    corr = float(np.corrcoef(lv, lc)[0, 1])
    return corr if math.isfinite(corr) else 0.0


def _has_real_tremor_signal(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    *,
    mean_v_px_s: float,
    max_perp_dev_px: float,
) -> bool:
    """Reject sub-0.05 px decimal-rounding sawtooth artifacts on straight lines."""
    if max_perp_dev_px >= 0.05:
        return True
    dur = float(ts[-1] - ts[0])
    if dur <= 0.05:
        return False
    keep = np.concatenate([[True], np.diff(ts) > 1e-9])
    t_u, x_u, y_u = ts[keep], xs[keep], ys[keep]
    if len(t_u) < 6:
        return False
    fs = 200.0
    n = max(64, int(round(dur * fs)) + 1)
    grid = np.linspace(float(t_u[0]), float(t_u[-1]), n)
    vx = np.gradient(np.interp(grid, t_u, x_u), 1.0 / fs)
    vy = np.gradient(np.interp(grid, t_u, y_u), 1.0 / fs)
    w = max(3, int(round(fs / 5.0)))
    resid_std = float(np.std(vx - _movavg(vx, w)) + np.std(vy - _movavg(vy, w)))
    return resid_std >= max(5.0, 0.01 * max(mean_v_px_s, 1.0))


def _verdict_for_score(score: float) -> str:
    if score >= 80.0:
        return "Human-Like"
    if score >= 50.0:
        return "Borderline"
    return "Synthetic Flag"


# --------------------------------------------------------------------------- #
# Core grader API
# --------------------------------------------------------------------------- #
def grade_trajectory(
    points: Sequence[tuple[float, float, float]],
    *,
    target_width: float = DEMO_TARGET_WIDTH,
) -> dict[str, Any]:
    """Grade one ``(x, y, t)`` pointer trajectory against 6 biomechanical checks.

    Returns a JSON-serializable dictionary containing:
      * ``score`` — weighted 0-100 biomechanical score
      * ``verdict`` — ``"Human-Like"`` (>= 80), ``"Borderline"`` (>= 50), or ``"Synthetic Flag"``
      * ``metrics`` — complete kinematic, spectral, curvature, and polling metrics
      * ``checks`` — per-check pass/fail, subscore, weight, measured value, and target band
      * ``diagnostics`` — human-readable list explaining synthetic tells
    """
    if len(points) < MIN_TRACE_POINTS:
        raise ValueError(
            f"trajectory too short: got {len(points)} points, need at least {MIN_TRACE_POINTS}"
        )

    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("points must be a sequence of (x, y, t) triples")
    arr = arr[:, :3]
    if not np.all(np.isfinite(arr)):
        raise ValueError("trajectory contains NaN or infinite values")

    xs = arr[:, 0]
    ys = arr[:, 1]
    ts = arr[:, 2] - float(arr[0, 2])
    if np.any(np.diff(ts) < -1e-9):
        raise ValueError("trajectory timestamps must be non-decreasing")
    dur_s = float(ts[-1])
    if dur_s <= 1e-9:
        raise ValueError("trajectory has zero total duration")

    rm = reach_metrics(xs, ys, ts, target_width=float(target_width))
    vel = sliding_window_velocity(xs, ys, ts, window_s=_VEL_WINDOW_S)
    v_mean = float(np.mean(vel)) if vel.size else 0.0
    velocity_cv = float(np.std(vel) / v_mean) if v_mean > 1e-9 else 0.0

    path_ratio = float(rm["path_ratio"])
    t_peak = float(rm["t_peak"])
    lateral_bow_pct = float(rm["lateral_bow"]) * 100.0
    peak_speed_px_s = float(rm["peak_v_px_s"])
    mean_speed_px_s = float(rm["mean_v_px_s"])
    max_perp_dev_px = float(rm["max_perp_dev_px"])
    chord_px = float(rm["chord_px"])
    fitts_id = float(rm["fitts_id_bits"])
    duration_ms = dur_s * 1000.0

    tremor_ratio = (
        float(rm["tremor_8_12hz_ratio"])
        if _has_real_tremor_signal(
            xs, ys, ts, mean_v_px_s=mean_speed_px_s, max_perp_dev_px=max_perp_dev_px
        )
        else 0.0
    )
    power_law_r = _compute_power_law_r(xs, ys, ts, max_perp_dev_px=max_perp_dev_px)

    stream_tuples = [(float(xs[i]), float(ys[i]), float(ts[i])) for i in range(len(ts))]
    effective_hz = float(poll_interval_hz(stream_tuples))
    round_ms_grid = bool(is_on_round_ms_grid(stream_tuples))

    diagnostics: list[str] = []

    # 1. Asymmetric ballistic bell (Plamondon Sigma-Lognormal t_peak in [0.28, 0.50])
    s_bell = 0.0 if t_peak <= 0.001 else _band_score(t_peak, 0.28, 0.50, 0.14)
    pass_bell = 0.28 <= t_peak <= 0.50
    if pass_bell:
        bell_detail = f"t_peak={t_peak:.3f} sits inside Plamondon [0.28, 0.50] ballistic bell band"
    elif t_peak <= 0.001:
        bell_detail = (
            f"t_peak={t_peak:.3f} outside Plamondon [0.28, 0.50] bell band: "
            "constant-velocity progression with no ballistic acceleration bell"
        )
        diagnostics.append(bell_detail)
    elif t_peak < 0.28:
        bell_detail = (
            f"t_peak={t_peak:.3f} outside Plamondon [0.28, 0.50] bell band: "
            "abnormally early velocity spike"
        )
        diagnostics.append(bell_detail)
    else:
        bell_detail = (
            f"t_peak={t_peak:.3f} outside Plamondon [0.28, 0.50] bell band: "
            "symmetric or back-loaded velocity profile"
        )
        diagnostics.append(bell_detail)

    # 2. Non-linear geometric path (path_ratio in [1.012, 1.180])
    if path_ratio < 1.003:
        s_path = 0.0
    elif path_ratio < 1.012:
        s_path = 0.70 * (path_ratio - 1.003) / (1.012 - 1.003)
    else:
        s_path = _band_score(path_ratio, 1.012, 1.18, 0.18)
    pass_path = 1.012 <= path_ratio <= 1.18
    if pass_path:
        path_detail = f"Path ratio {path_ratio:.4f} matches curved human reach band [1.012, 1.180]"
    elif path_ratio < 1.003:
        path_detail = f"Path ratio {path_ratio:.4f} (< 1.003): geometrically straight trajectory"
        diagnostics.append(path_detail)
    elif path_ratio < 1.012:
        path_detail = f"Path ratio {path_ratio:.4f} (< 1.012): under-curved quasi-linear path"
        diagnostics.append(path_detail)
    else:
        path_detail = f"Path ratio {path_ratio:.4f} (> 1.180): excessive wandering or random-walk jitter"
        diagnostics.append(path_detail)

    # 3. Velocity variance (25 ms sliding-window speed CV in [0.45, 1.35])
    s_vcv = 0.0 if velocity_cv < 0.05 else _band_score(velocity_cv, 0.45, 1.35, 0.35)
    pass_vcv = 0.45 <= velocity_cv <= 1.35
    if pass_vcv:
        vcv_detail = f"Velocity CV {velocity_cv:.3f} reflects natural launch-cruise-brake modulation"
    elif velocity_cv < 0.05:
        vcv_detail = f"Velocity CV {velocity_cv:.3f} (< 0.05): flat constant-speed robotic motion"
        diagnostics.append(vcv_detail)
    elif velocity_cv < 0.45:
        vcv_detail = (
            f"Velocity CV {velocity_cv:.3f} (< 0.45): overly uniform or velocity-clipped profile"
        )
        diagnostics.append(vcv_detail)
    else:
        vcv_detail = f"Velocity CV {velocity_cv:.3f} (> 1.35): erratic stop-start speed spikes"
        diagnostics.append(vcv_detail)

    # 4. Curvature & ergonomic lateral bow band ([2.0%, 14.0%] + Two-Thirds Power Law sanity)
    s_curv = _band_score(
        lateral_bow_pct, 2.0, 14.0, 2.0 if lateral_bow_pct < 2.0 else 8.0
    )
    if power_law_r > 0.15:
        s_curv *= 0.70
    pass_curv = (2.0 <= lateral_bow_pct <= 14.0) and (power_law_r <= 0.15)
    if pass_curv:
        curv_detail = (
            f"Lateral bow {lateral_bow_pct:.2f}% in [2.0%, 14.0%] "
            f"(Two-Thirds Power Law r={power_law_r:+.3f})"
        )
    elif lateral_bow_pct < 0.2:
        curv_detail = f"Lateral bow {lateral_bow_pct:.2f}% (< 2.0%): zero ergonomic wrist/forearm arc"
        diagnostics.append(curv_detail)
    elif lateral_bow_pct < 2.0:
        curv_detail = f"Lateral bow {lateral_bow_pct:.2f}% (< 2.0%): abnormally flat path lacking natural arc"
        diagnostics.append(curv_detail)
    elif lateral_bow_pct > 14.0:
        curv_detail = f"Lateral bow {lateral_bow_pct:.2f}% (> 14.0%): exaggerated unnatural detour arc"
        diagnostics.append(curv_detail)
    else:
        curv_detail = (
            f"Log-speed vs log-curvature r={power_law_r:+.3f} (> +0.15): "
            "accelerates inside curves, violating Two-Thirds Power Law"
        )
        diagnostics.append(curv_detail)

    # 5. Physiological narrowband 8-12 Hz tremor over 20-50 Hz floor
    s_trem = 0.0 if tremor_ratio <= 0.05 else float(max(0.0, min(1.0, (tremor_ratio - 1.5) / 4.5)))
    pass_trem = tremor_ratio >= 4.5
    if pass_trem:
        trem_detail = f"8-12 Hz / 20-50 Hz spectral ratio {tremor_ratio:.2f}x confirms physiological tremor"
    elif tremor_ratio <= 0.05:
        trem_detail = "Zero narrowband 8-12 Hz physiological tremor (ratio 0.00x)"
        diagnostics.append(trem_detail)
    else:
        trem_detail = (
            f"Weak 8-12 Hz physiological tremor ratio {tremor_ratio:.2f}x (< 4.5x): "
            "broadband jitter or flat spectral floor"
        )
        diagnostics.append(trem_detail)

    # 6. HID polling density & non-round-ms clock cadence
    if 110.0 <= effective_hz <= 2000.0:
        s_hz = 1.0
    elif 55.0 <= effective_hz < 110.0:
        s_hz = 0.80
    elif effective_hz < 55.0:
        s_hz = max(0.0, 0.80 * (effective_hz - 15.0) / 40.0)
    else:
        s_hz = max(0.0, 1.0 - (effective_hz - 2000.0) / 2000.0)
    if round_ms_grid:
        s_hz *= 0.30
    pass_hz = (55.0 <= effective_hz <= 2000.0) and (not round_ms_grid)
    if pass_hz:
        hz_detail = f"Effective polling {effective_hz:.1f} Hz with organic non-grid interval jitter"
    elif effective_hz < 55.0:
        hz_detail = (
            f"Sparse polling density {effective_hz:.1f} Hz (< 55 Hz): "
            "below realistic display/HID capture cadence"
        )
        diagnostics.append(hz_detail)
    elif effective_hz > 2000.0:
        hz_detail = (
            f"Implausible polling density {effective_hz:.1f} Hz (> 2000 Hz): "
            "synthetic sub-millisecond timer cadence"
        )
        diagnostics.append(hz_detail)
    else:
        hz_detail = (
            f"Timestamps pinned to exact round-ms intervals ({effective_hz:.1f} Hz): "
            "synthetic sleep-loop polling cadence"
        )
        diagnostics.append(hz_detail)

    checks: dict[str, dict[str, Any]] = {
        "asymmetric_bell": {
            "passed": pass_bell,
            "score": round(s_bell * 100.0, 1),
            "weight": CHECK_WEIGHTS["asymmetric_bell"],
            "measured": round(t_peak, 4),
            "target": "[0.28, 0.50]",
            "detail": bell_detail,
        },
        "non_linear_path": {
            "passed": pass_path,
            "score": round(s_path * 100.0, 1),
            "weight": CHECK_WEIGHTS["non_linear_path"],
            "measured": round(path_ratio, 5),
            "target": "[1.012, 1.180]",
            "detail": path_detail,
        },
        "velocity_variance": {
            "passed": pass_vcv,
            "score": round(s_vcv * 100.0, 1),
            "weight": CHECK_WEIGHTS["velocity_variance"],
            "measured": round(velocity_cv, 4),
            "target": "[0.45, 1.35]",
            "detail": vcv_detail,
        },
        "curvature_band": {
            "passed": pass_curv,
            "score": round(s_curv * 100.0, 1),
            "weight": CHECK_WEIGHTS["curvature_band"],
            "measured": round(lateral_bow_pct, 2),
            "target": "[2.0%, 14.0%]",
            "detail": curv_detail,
        },
        "physiological_tremor": {
            "passed": pass_trem,
            "score": round(s_trem * 100.0, 1),
            "weight": CHECK_WEIGHTS["physiological_tremor"],
            "measured": round(tremor_ratio, 4),
            "target": ">= 4.5x",
            "detail": trem_detail,
        },
        "hid_polling_density": {
            "passed": pass_hz,
            "score": round(s_hz * 100.0, 1),
            "weight": CHECK_WEIGHTS["hid_polling_density"],
            "measured": round(effective_hz, 1),
            "target": "55-2000 Hz, off-grid",
            "detail": hz_detail,
        },
    }

    total_score = round(
        sum(CHECK_WEIGHTS[name] * float(checks[name]["score"]) for name in CHECK_WEIGHTS),
        1,
    )
    verdict = _verdict_for_score(total_score)

    return {
        "score": total_score,
        "verdict": verdict,
        "metrics": {
            "n_points": int(len(ts)),
            "path_ratio": round(path_ratio, 5),
            "t_peak": round(t_peak, 4),
            "lateral_bow_pct": round(lateral_bow_pct, 2),
            "peak_speed_px_s": round(peak_speed_px_s, 1),
            "mean_speed_px_s": round(mean_speed_px_s, 1),
            "velocity_cv": round(velocity_cv, 4),
            "power_law_r": round(power_law_r, 4),
            "tremor_8_12_ratio": round(tremor_ratio, 4),
            "effective_hz": round(effective_hz, 1),
            "duration_ms": round(duration_ms, 2),
            "chord_px": round(chord_px, 2),
            "fitts_id": round(fitts_id, 4),
            "has_corrective_submovement": bool(rm["has_corrective_submovement"]),
            "round_ms_grid": round_ms_grid,
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def grade_demo_comparison(
    *,
    seed: int = 42,
    poll_hz: float = 500.0,
) -> dict[str, Any]:
    """Grade ``linear_robot``, ``windmouse``, and ``sigma_lognormal_v4`` on the same reach."""
    models_out: dict[str, Any] = {}
    for model_name in MODELS:
        sim = simulate_single_reach(
            model_name,
            DEMO_START,
            DEMO_END,
            persona_id="subject_01",
            version="v4",
            seed=int(seed),
            poll_hz=float(poll_hz),
            target_width=DEMO_TARGET_WIDTH,
        )
        pts = [(float(p["x"]), float(p["y"]), float(p["t"])) for p in sim["points"]]
        models_out[model_name] = grade_trajectory(pts, target_width=DEMO_TARGET_WIDTH)

    return {
        "reach": {
            "start": [DEMO_START[0], DEMO_START[1]],
            "end": [DEMO_END[0], DEMO_END[1]],
            "target_width": DEMO_TARGET_WIDTH,
            "seed": int(seed),
            "poll_hz": float(poll_hz),
        },
        "models": models_out,
    }


# --------------------------------------------------------------------------- #
# Terminal scorecard formatters
# --------------------------------------------------------------------------- #
def format_grade_report(result: Mapping[str, Any]) -> str:
    """Format a single trajectory grade dictionary as a crisp terminal scorecard."""
    score = float(result["score"])
    verdict = str(result["verdict"])
    metrics = result["metrics"]
    checks = result["checks"]
    diagnostics = result["diagnostics"]

    lines = [
        "=" * 78,
        f"HUMAN-KINEMATICS TRAJECTORY GRADE   SCORE: {score:5.1f} / 100   VERDICT: {verdict}",
        "=" * 78,
        (
            f"Samples: {metrics['n_points']}  |  Duration: {metrics['duration_ms']:.1f} ms  |  "
            f"Chord: {metrics['chord_px']:.1f} px  |  Fitts ID: {metrics['fitts_id']:.2f} bits"
        ),
        (
            f"Peak v: {metrics['peak_speed_px_s']:.0f} px/s  |  Mean v: {metrics['mean_speed_px_s']:.0f} px/s  |  "
            f"Power-Law r: {metrics['power_law_r']:+.3f}  |  Polling: {metrics['effective_hz']:.1f} Hz"
        ),
        "",
        f"{'Physiological Check':<24} {'Measured':>12} {'Human Band':>20} {'Score':>8} {'Status':>8}",
        "-" * 78,
    ]

    display_measured = {
        "asymmetric_bell": f"{metrics['t_peak']:.3f}",
        "non_linear_path": f"{metrics['path_ratio']:.4f}",
        "velocity_variance": f"{metrics['velocity_cv']:.3f}",
        "curvature_band": f"{metrics['lateral_bow_pct']:.2f}%",
        "physiological_tremor": f"{metrics['tremor_8_12_ratio']:.2f}x",
        "hid_polling_density": f"{metrics['effective_hz']:.1f} Hz",
    }

    for check_name in CHECK_WEIGHTS:
        chk = checks[check_name]
        status = "PASS" if chk["passed"] else "FAIL"
        lines.append(
            f"{check_name:<24} {display_measured[check_name]:>12} "
            f"{str(chk['target']):>20} {float(chk['score']):>7.1f} {status:>8}"
        )

    lines.append("-" * 78)
    if diagnostics:
        lines.append("Diagnostics (Synthetic Tells):")
        for msg in diagnostics:
            lines.append(f"  - {msg}")
    else:
        lines.append("Diagnostics: No synthetic tells detected; all 6 biomechanical checks passed.")
    return "\n".join(lines)


def format_demo_comparison(comparison: Mapping[str, Any]) -> str:
    """Format a 3-model side-by-side comparison table from :func:`grade_demo_comparison`."""
    reach = comparison["reach"]
    models = comparison["models"]
    lines = [
        (
            f"human-kinematics grade --demo-compare  "
            f"(reach {tuple(reach['start'])} -> {tuple(reach['end'])}, "
            f"seed={reach['seed']}, poll_hz={reach['poll_hz']:g})"
        ),
        "",
        f"{'Metric / Check':<28} {'linear_robot':>15} {'windmouse':>15} {'sigma_lognormal_v4':>20}",
        "-" * 82,
    ]

    def row(label: str, getter) -> None:
        vals = [getter(models[m]) for m in MODELS]
        lines.append(f"{label:<28} {vals[0]:>15} {vals[1]:>15} {vals[2]:>20}")

    row("Path Ratio", lambda r: f"{r['metrics']['path_ratio']:.4f}")
    row("t_peak (25 ms vel)", lambda r: f"{r['metrics']['t_peak']:.3f}")
    row("Lateral Bow (%)", lambda r: f"{r['metrics']['lateral_bow_pct']:.2f}%")
    row("Velocity CV", lambda r: f"{r['metrics']['velocity_cv']:.3f}")
    row("Power-Law r", lambda r: f"{r['metrics']['power_law_r']:+.3f}")
    row("Tremor 8-12/20-50 Hz", lambda r: f"{r['metrics']['tremor_8_12_ratio']:.2f}x")
    row("Effective Polling (Hz)", lambda r: f"{r['metrics']['effective_hz']:.1f}")
    row("Round-ms Grid", lambda r: "YES" if r["metrics"]["round_ms_grid"] else "no")
    lines.append("-" * 82)
    row("Biomechanical Score (/100)", lambda r: f"{r['score']:.1f}")
    row("Verdict", lambda r: str(r["verdict"]))
    lines.append("-" * 82)
    for model_name in MODELS:
        diags = models[model_name]["diagnostics"]
        if diags:
            lines.append(f"[{model_name}] tells: {'; '.join(diags[:3])}")
        else:
            lines.append(f"[{model_name}] tells: none (all 6 physiological checks passed)")
    return "\n".join(lines)
