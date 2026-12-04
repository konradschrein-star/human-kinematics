"""Tests for benchmark harness, loopback Motion Lab HTTP server, CLI, and golden samples."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from human_kinematics.benchmark import (
    benchmark_models,
    simulate_single_reach,
    simulate_typing,
)
from human_kinematics.cli import build_parser, main
from human_kinematics.server import create_server


def test_benchmark_separates_sigma_lognormal_from_baselines() -> None:
    report = benchmark_models(n_reaches=36, n_personas=6, seed=42)
    models = report["models"]
    lin = models["linear_robot"]
    wm = models["windmouse"]
    sig = models["sigma_lognormal_v4"]

    assert sig["overall_human_likeness_score"] > wm["overall_human_likeness_score"] + 20.0
    assert wm["overall_human_likeness_score"] > lin["overall_human_likeness_score"] + 15.0

    # Linear robot is perfectly straight; Sigma-Lognormal v4 has ergonomic curvature.
    assert lin["straight_rate"] == pytest.approx(1.0)
    assert sig["straight_rate"] < 0.05

    # Fitts's Law R^2 strongly favors Sigma-Lognormal v4 on factorial (D x W) targets.
    assert sig["fitts_r2"] > 0.70
    assert sig["fitts_r2"] > lin["fitts_r2"] + 0.30
    assert sig["fitts_r2"] > wm["fitts_r2"] + 0.30

    # Tremor ratio and cohort diversity clearly separate v4.
    assert sig["tremor_8_12hz_ratio"] > wm["tremor_8_12hz_ratio"]
    assert sig["population_min_trait_distance"] > 0.20
    assert lin["population_min_trait_distance"] == 0.0
    assert wm["population_min_trait_distance"] == 0.0


def test_simulate_single_reach_and_typing_shapes() -> None:
    reach = simulate_single_reach(
        "sigma_lognormal_v4",
        (120.0, 540.0),
        (860.0, 240.0),
        persona_id="subject_01",
        version="v4",
        seed=42,
        poll_hz=500.0,
        target_width=40.0,
    )
    assert reach["model"] == "sigma_lognormal_v4"
    assert len(reach["points"]) > 30
    assert len(reach["coalesced"]) >= 3
    assert set(reach["points"][0].keys()) == {"x", "y", "t", "v"}
    assert set(reach["coalesced"][0].keys()) == {"x", "y", "t"}
    assert reach["metrics"]["path_ratio"] > 1.003

    typing = simulate_typing("Hello kinematic world.", persona_id="subject_01", seed=42)
    assert typing["committed_text"] == "Hello kinematic world."
    assert len(typing["events"]) >= len("Hello kinematic world.")
    assert set(typing["events"][0].keys()) == {"char", "down_t", "up_t", "is_error", "is_backspace"}


def test_motion_lab_http_server_loopback() -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /api/health
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["package"] == "human-kinematics"
            assert "sigma_lognormal_v4" in data["models"]

        # 2. POST /api/simulate/reach
        req = urllib.request.Request(
            f"{base}/api/simulate/reach",
            data=json.dumps({
                "model": "sigma_lognormal_v4",
                "start": [120, 540],
                "end": [860, 240],
                "persona_id": "subject_01",
                "seed": 42,
                "poll_hz": 500,
                "target_width": 40,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "http://localhost:5173"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
            body = json.loads(resp.read().decode("utf-8"))
            assert body["model"] == "sigma_lognormal_v4"
            assert len(body["points"]) > 20

        # 3. POST /api/simulate/typing
        req_t = urllib.request.Request(
            f"{base}/api/simulate/typing",
            data=json.dumps({"text": "Fitts law test.", "seed": 7}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_t, timeout=5) as resp:
            assert resp.status == 200
            body_t = json.loads(resp.read().decode("utf-8"))
            assert body_t["committed_text"] == "Fitts law test."

        # 4. GET /api/benchmark
        with urllib.request.urlopen(f"{base}/api/benchmark?reaches=18&seed=42", timeout=15) as resp:
            assert resp.status == 200
            body_b = json.loads(resp.read().decode("utf-8"))
            assert body_b["config"]["n_reaches"] == 18
            assert "sigma_lognormal_v4" in body_b["models"]

        # 5. Unknown API route returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/does-not-exist", timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_motion_lab_static_server_blocks_sibling_path_traversal(tmp_path: Path) -> None:
    static_dir = tmp_path / "dist"
    sibling_dir = tmp_path / "dist_secret"
    static_dir.mkdir()
    sibling_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    (sibling_dir / "secret.txt").write_text("TOP_SECRET_MARKER", encoding="utf-8")
    (tmp_path / "parent_secret.txt").write_text("PARENT_SECRET_MARKER", encoding="utf-8")

    server = create_server(host="127.0.0.1", port=0, static_dir=static_dir)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            # Valid root request serves static index.html
            conn.request("GET", "/")
            resp_ok = conn.getresponse()
            body_ok = resp_ok.read().decode("utf-8")
            assert resp_ok.status == 200
            assert "ok" in body_ok

            # Sibling prefix traversal (raw and percent-encoded) and parent traversal must be 403
            for attack_path in (
                "/../dist_secret/secret.txt",
                "/%2e%2e/dist_secret/secret.txt",
                "/../parent_secret.txt",
            ):
                conn.request("GET", attack_path)
                resp = conn.getresponse()
                body = resp.read().decode("utf-8")
                assert resp.status == 403, f"expected 403 for {attack_path}, got {resp.status}"
                assert "SECRET_MARKER" not in body
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_cli_subcommands_and_hidden_tezer_easter_egg(capsys: pytest.CaptureFixture[str]) -> None:
    # Hidden flag must not appear in --help text.
    help_text = build_parser().format_help()
    assert "--tezer" not in help_text

    # Top-level --tezer Easter egg.
    assert main(["--tezer"]) == 0
    out = capsys.readouterr().out
    assert "Tezer is the man" in out

    # Subcommand about --tezer Easter egg.
    assert main(["about", "--tezer"]) == 0
    out2 = capsys.readouterr().out
    assert "Tezer is the man" in out2

    # simulate --json
    assert main([
        "simulate",
        "--model", "sigma_lognormal_v4",
        "--from", "120,540",
        "--to", "860,240",
        "--json",
    ]) == 0
    sim_json = json.loads(capsys.readouterr().out)
    assert sim_json["model"] == "sigma_lognormal_v4"
    assert len(sim_json["points"]) > 20

    # type --json
    assert main(["type", "Hello world", "--seed", "42", "--json"]) == 0
    type_json = json.loads(capsys.readouterr().out)
    assert type_json["committed_text"] == "Hello world"

    # bench --reaches 18 --json
    assert main(["bench", "--reaches", "18", "--personas", "4", "--seed", "42", "--json"]) == 0
    bench_json = json.loads(capsys.readouterr().out)
    assert set(bench_json["models"].keys()) == {"linear_robot", "windmouse", "sigma_lognormal_v4"}


def test_golden_samples_fixture_valid() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    golden_path = repo_root / "web" / "src" / "data" / "golden-samples.json"
    assert golden_path.is_file(), f"missing golden fixture: {golden_path}"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    assert data["benchmark"]["config"]["n_reaches"] == 60
    assert len(data["fitts_grid"]["targets"]) == 8
    for model in ("linear_robot", "windmouse", "sigma_lognormal_v4"):
        assert len(data["fitts_grid"]["traces"][model]["reaches"]) == 8
    assert data["typing_sample"]["committed_text"] == "The quick brown fox jumps over the lazy dog."
