"""Unit and CLI tests for the biomechanical trajectory grader and scientific companions."""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import pytest

import human_kinematics as hk
from human_kinematics.benchmark import simulate_single_reach
from human_kinematics.cli import build_parser, main
from human_kinematics.grader import (
    CHECK_WEIGHTS,
    format_demo_comparison,
    format_grade_report,
    grade_demo_comparison,
    grade_trajectory,
    load_trace_file,
    parse_trace_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_EXPECTED_METRICS = {
    "path_ratio",
    "t_peak",
    "lateral_bow_pct",
    "peak_speed_px_s",
    "mean_speed_px_s",
    "velocity_cv",
    "power_law_r",
    "tremor_8_12_ratio",
    "effective_hz",
    "duration_ms",
    "chord_px",
    "fitts_id",
}

_EXPECTED_CHECKS = {
    "asymmetric_bell",
    "non_linear_path",
    "velocity_variance",
    "curvature_band",
    "physiological_tremor",
    "hid_polling_density",
}


def test_public_exports_present() -> None:
    for symbol in (
        "parse_trace_payload",
        "load_trace_file",
        "grade_trajectory",
        "grade_demo_comparison",
        "format_grade_report",
        "format_demo_comparison",
    ):
        assert hasattr(hk, symbol)
        assert symbol in hk.__all__
    assert sum(CHECK_WEIGHTS.values()) == pytest.approx(1.0)


def test_parse_json_formats_and_ms_auto_detection() -> None:
    # 1. Array of [x, y, t] in seconds
    arr_payload = json.dumps([[0, 0, 10.0], [10, 5, 10.01], [20, 10, 10.02], [30, 15, 10.03], [40, 20, 10.04]])
    pts = parse_trace_payload(arr_payload, suffix=".json")
    assert len(pts) == 5
    assert pts[0][2] == pytest.approx(0.0)
    assert pts[-1][2] == pytest.approx(0.04)

    # 2. List of dicts with explicit t_ms
    dict_ms = json.dumps([
        {"x": 100.0 + i * 20.0, "y": 200.0 + i * 5.0, "t_ms": 1000.0 + i * 2.0}
        for i in range(6)
    ])
    pts_ms = parse_trace_payload(dict_ms, suffix=".json")
    assert pts_ms[0][2] == pytest.approx(0.0)
    assert pts_ms[-1][2] == pytest.approx(0.010)

    # 3. Auto-detect milliseconds from large max_dt (> 2.0) and epoch ms
    epoch_ms = json.dumps([
        [10.0 * i, 5.0 * i, 1_710_000_000_000.0 + i * 8.0]
        for i in range(10)
    ])
    pts_epoch = parse_trace_payload(epoch_ms, suffix=".json")
    assert pts_epoch[0][2] == pytest.approx(0.0)
    assert pts_epoch[-1][2] == pytest.approx(0.072)

    # 4. Auto-detect milliseconds from total duration > 20.0 (e.g. 500 Hz in ms -> dt=2.0 ms)
    high_rate_ms = json.dumps([
        {"x": float(i * 4), "y": float(i * 2), "t": float(i * 2)}
        for i in range(100)
    ])
    pts_hr = parse_trace_payload(high_rate_ms, suffix=".json")
    assert pts_hr[-1][2] == pytest.approx(0.198)

    # 5. Direct simulate_single_reach output object {"points": [...]}
    sim = simulate_single_reach("sigma_lognormal_v4", (120.0, 220.0), (720.0, 410.0), seed=42)
    pts_sim = parse_trace_payload(json.dumps(sim), suffix=".json")
    assert len(pts_sim) == len(sim["points"])
    assert pts_sim[0][2] == pytest.approx(0.0)


def test_parse_csv_with_and_without_header_and_load_file(tmp_path: Path) -> None:
    csv_sec = "\n".join([
        "# recorded trace",
        "x,y,t,v",
        "100,200,0.000,0",
        "120,210,0.010,2200",
        "150,225,0.020,3300",
        "180,240,0.030,3300",
        "200,250,0.040,2200",
    ])
    pts_sec = parse_trace_payload(csv_sec, suffix=".csv")
    assert len(pts_sec) == 5
    assert pts_sec[-1][2] == pytest.approx(0.040)

    csv_ms_header = "\n".join([
        "x,y,t_ms",
        *[f"{100 + i * 15},{200 + i * 5},{i * 10}" for i in range(8)],
    ])
    csv_path = tmp_path / "trace.csv"
    csv_path.write_text(csv_ms_header, encoding="utf-8")
    pts_csv = load_trace_file(csv_path)
    assert len(pts_csv) == 8
    assert pts_csv[-1][2] == pytest.approx(0.070)

    # Headerless CSV with ms auto-detection
    csv_no_hdr = "\n".join([f"{i * 25},{i * 10},{i * 12}" for i in range(10)])
    pts_no_hdr = parse_trace_payload(csv_no_hdr, suffix=".csv")
    assert len(pts_no_hdr) == 10
    assert pts_no_hdr[-1][2] == pytest.approx(0.108)

    # JSON file via load_trace_file
    json_path = tmp_path / "trace.json"
    sim = simulate_single_reach("linear_robot", (120.0, 220.0), (720.0, 410.0), seed=42)
    json_path.write_text(json.dumps(sim), encoding="utf-8")
    pts_json = load_trace_file(json_path)
    assert len(pts_json) == len(sim["points"])


@pytest.mark.parametrize(
    "bad_payload,suffix",
    [
        ("", ".json"),
        ("   \n  ", ".csv"),
        ("{not valid json", ".json"),
        (json.dumps({"unknown": []}), ".json"),
        (json.dumps([[0, 0, 0.0], [1, 1, 0.1], [2, 2, 0.2], [3, 3, 0.3]]), ".json"),
        (json.dumps([[0, 0, 0.0], [1, float("nan"), 0.1], [2, 2, 0.2], [3, 3, 0.3], [4, 4, 0.4]]), ".json"),
        (json.dumps([[0, 0, 0.0], [1, 1, 0.2], [2, 2, 0.1], [3, 3, 0.3], [4, 4, 0.4]]), ".json"),
        (json.dumps([[0, 0, 1.0], [1, 1, 1.0], [2, 2, 1.0], [3, 3, 1.0], [4, 4, 1.0]]), ".json"),
        (json.dumps([[True, 0, 0.0], [1, 1, 0.1], [2, 2, 0.2], [3, 3, 0.3], [4, 4, 0.4]]), ".json"),
        ("a,b,c\n1,2,3\n4,5,6\n7,8,9\n10,11,12\n13,14,15", ".csv"),
        ("x,y,t\n0,0,0\n1,1\n2,2,0.2\n3,3,0.3\n4,4,0.4", ".csv"),
    ],
)
def test_parse_rejects_malformed_or_short_traces(bad_payload: str, suffix: str) -> None:
    with pytest.raises(ValueError):
        parse_trace_payload(bad_payload, suffix=suffix)


def test_grade_trajectory_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        grade_trajectory([(0.0, 0.0, 0.0), (10.0, 10.0, 0.1)])
    with pytest.raises(ValueError):
        grade_trajectory([(float(i), math.nan if i == 2 else float(i), i * 0.01) for i in range(6)])
    with pytest.raises(ValueError):
        grade_trajectory([(float(i), float(i), 0.0) for i in range(6)])


def test_grade_trajectory_metrics_checks_and_diagnostics() -> None:
    sim_lin = simulate_single_reach("linear_robot", (120.0, 220.0), (720.0, 410.0), seed=42, poll_hz=500.0)
    lin_pts = [(p["x"], p["y"], p["t"]) for p in sim_lin["points"]]
    lin_grade = grade_trajectory(lin_pts, target_width=40.0)

    assert _EXPECTED_METRICS.issubset(lin_grade["metrics"].keys())
    assert set(lin_grade["checks"].keys()) == _EXPECTED_CHECKS
    assert lin_grade["score"] < 45.0
    assert lin_grade["verdict"] == "Synthetic Flag"
    assert lin_grade["checks"]["non_linear_path"]["passed"] is False
    assert lin_grade["checks"]["asymmetric_bell"]["passed"] is False
    assert lin_grade["checks"]["physiological_tremor"]["passed"] is False
    diag_blob = "\n".join(lin_grade["diagnostics"]).lower()
    assert "straight" in diag_blob
    assert "t_peak" in diag_blob
    assert "tremor" in diag_blob

    sim_sig = simulate_single_reach("sigma_lognormal_v4", (120.0, 220.0), (720.0, 410.0), seed=42, poll_hz=500.0)
    sig_pts = [(p["x"], p["y"], p["t"]) for p in sim_sig["points"]]
    sig_grade = grade_trajectory(sig_pts, target_width=40.0)

    assert _EXPECTED_METRICS.issubset(sig_grade["metrics"].keys())
    assert set(sig_grade["checks"].keys()) == _EXPECTED_CHECKS
    assert sig_grade["score"] >= 80.0
    assert sig_grade["verdict"] == "Human-Like"
    assert sig_grade["metrics"]["power_law_r"] < 0.0
    assert sig_grade["metrics"]["tremor_8_12_ratio"] >= 4.5

    # Coalesced 60 Hz browser stream should also grade as Human-Like
    coal_pts = [(p["x"], p["y"], p["t"]) for p in sim_sig["coalesced"]]
    coal_grade = grade_trajectory(coal_pts, target_width=40.0)
    assert coal_grade["score"] >= 80.0
    assert coal_grade["verdict"] == "Human-Like"

    # Sparse 20 Hz linear waypoints should fail polling density
    sparse_pts = [(100.0 + i * 40.0, 200.0 + i * 10.0, i * 0.05) for i in range(12)]
    sparse_grade = grade_trajectory(sparse_pts)
    assert sparse_grade["checks"]["hid_polling_density"]["passed"] is False
    assert any("sparse" in msg.lower() for msg in sparse_grade["diagnostics"])

    # Formatter output smoke check
    report_txt = format_grade_report(lin_grade)
    assert "Synthetic Flag" in report_txt
    for check_name in _EXPECTED_CHECKS:
        assert check_name in report_txt


def test_grade_demo_comparison_separates_models() -> None:
    comp = grade_demo_comparison(seed=42, poll_hz=500.0)
    assert comp["reach"]["start"] == [120.0, 220.0]
    assert comp["reach"]["end"] == [720.0, 410.0]
    models = comp["models"]
    assert set(models.keys()) == {"linear_robot", "windmouse", "sigma_lognormal_v4"}

    lin = models["linear_robot"]
    wm = models["windmouse"]
    sig = models["sigma_lognormal_v4"]

    assert lin["score"] < 45.0
    assert lin["verdict"] == "Synthetic Flag"
    assert sig["score"] >= 80.0
    assert sig["verdict"] == "Human-Like"
    assert sig["score"] > wm["score"] > lin["score"]

    table = format_demo_comparison(comp)
    assert "linear_robot" in table
    assert "windmouse" in table
    assert "sigma_lognormal_v4" in table


def test_cli_grade_file_stdin_pipe_and_demo_compare(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Pipe `simulate --json` directly into `grade - --json` (Sigma-Lognormal v4)
    assert main([
        "simulate",
        "--model", "sigma_lognormal_v4",
        "--from", "120,220",
        "--to", "720,410",
        "--seed", "42",
        "--json",
    ]) == 0
    sim_stdout = capsys.readouterr().out

    monkeypatch.setattr(sys, "stdin", io.StringIO(sim_stdout))
    assert main(["grade", "-", "--json"]) == 0
    graded_sig = json.loads(capsys.readouterr().out)
    assert graded_sig["score"] >= 80.0
    assert graded_sig["verdict"] == "Human-Like"

    # 2. Pipe `linear_robot` into `grade -` (scorecard text output)
    assert main([
        "simulate",
        "--model", "linear_robot",
        "--from", "120,220",
        "--to", "720,410",
        "--json",
    ]) == 0
    lin_stdout = capsys.readouterr().out

    monkeypatch.setattr(sys, "stdin", io.StringIO(lin_stdout))
    assert main(["grade", "-"]) == 0
    lin_report = capsys.readouterr().out
    assert "Synthetic Flag" in lin_report

    # 3. Grade a CSV file from disk
    sim_obj = json.loads(sim_stdout)
    csv_file = tmp_path / "reach_ms.csv"
    csv_lines = ["x,y,t_ms"] + [
        f"{p['x']},{p['y']},{p['t'] * 1000.0:.3f}" for p in sim_obj["points"]
    ]
    csv_file.write_text("\n".join(csv_lines), encoding="utf-8")
    assert main(["grade", str(csv_file), "--target-width", "40", "--json"]) == 0
    graded_csv = json.loads(capsys.readouterr().out)
    assert graded_csv["score"] >= 80.0
    assert graded_csv["verdict"] == "Human-Like"

    # 4. --demo-compare JSON and table modes
    assert main(["grade", "--demo-compare", "--json"]) == 0
    comp_json = json.loads(capsys.readouterr().out)
    assert comp_json["models"]["linear_robot"]["score"] < 45.0
    assert comp_json["models"]["sigma_lognormal_v4"]["score"] >= 80.0

    assert main(["grade", "--demo-compare"]) == 0
    comp_table = capsys.readouterr().out
    assert "Synthetic Flag" in comp_table
    assert "Human-Like" in comp_table

    # 5. Error handling: missing trace_file and invalid file return exit code 2
    assert main(["grade"]) == 2
    assert "error:" in capsys.readouterr().err

    assert main(["grade", str(tmp_path / "does_not_exist.json")]) == 2
    assert "error:" in capsys.readouterr().err

    # 6. Hidden --tezer Easter egg preserved
    assert "--tezer" not in build_parser().format_help()
    assert main(["--tezer"]) == 0
    assert "Tezer is the man" in capsys.readouterr().out


def test_methodology_and_citation_companions() -> None:
    methodology = (REPO_ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    for heading in (
        "Sigma-Lognormal",
        "Fitts",
        "Two-Thirds Curvature Power Law",
        "Signal-Dependent Motor Noise",
        "22-Trait Population Hyperpriors",
        "QWERTY Biomechanical Typing Dynamics",
        "HID Polling Quantization",
        "Adversarial Classifier Panel",
    ):
        assert heading in methodology

    citation = (REPO_ROOT / "CITATION.bib").read_text(encoding="utf-8")
    assert "@software{human_kinematics_2026" in citation
    assert "{human-kinematics contributors}" in citation
    assert "PolyForm-Noncommercial-1.0.0" in citation
    assert citation.count("@article{") >= 8
