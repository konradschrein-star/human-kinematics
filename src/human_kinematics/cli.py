"""Command-line interface for ``human-kinematics``.

Subcommands:
  * ``human-kinematics bench [--reaches N] [--personas P] [--seed S] [--json]``
  * ``human-kinematics simulate --model ... --from x,y --to x,y [--json]``
  * ``human-kinematics type "Hello world" [--seed S] [--json]``
  * ``human-kinematics grade [trace_file] [--demo-compare] [--target-width 40] [--json]``
  * ``human-kinematics lab [--host 127.0.0.1] [--port 8780]``
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .benchmark import MODELS, benchmark_models, simulate_single_reach, simulate_typing
from .grader import (
    DEMO_TARGET_WIDTH,
    format_demo_comparison,
    format_grade_report,
    grade_demo_comparison,
    grade_trajectory,
    load_trace_file,
    parse_trace_payload,
)
from .server import DEFAULT_HOST, DEFAULT_PORT, run_server

__all__ = ["build_parser", "main"]

_TEZER_BANNER = """\
+======================================+
|                                      |
|          Tezer is the man            |
|                                      |
+======================================+"""


def _parse_point(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected 'x,y' coordinate pair, got {raw!r}")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid numeric coordinates {raw!r}") from exc


def _format_bench_table(report: dict) -> str:
    cfg = report["config"]
    models = report["models"]
    lines = [
        f"human-kinematics benchmark  (n_reaches={cfg['n_reaches']}, "
        f"n_personas={cfg['n_personas']}, seed={cfg['seed']}, "
        f"poll_hz={cfg['poll_rates_hz']})",
        "",
        f"{'Metric':<30} {'linear_robot':>14} {'windmouse':>14} {'sigma_lognormal_v4':>20}",
        "-" * 82,
    ]

    def row(label: str, getter) -> None:
        vals = [getter(models[m]) for m in MODELS]
        lines.append(f"{label:<30} {vals[0]:>14} {vals[1]:>14} {vals[2]:>20}")

    row("Path Ratio (median)", lambda m: f"{m['path_ratio']['median']:.4f}")
    row("Straight Rate (<1.003)", lambda m: f"{m['straight_rate'] * 100:.1f}%")
    row("t_peak (median, 25ms vel)", lambda m: f"{m['t_peak']['median']:.3f}")
    row("t_peak in [0.28, 0.50]", lambda m: f"{m['t_peak']['in_band_rate'] * 100:.1f}%")
    row("Lateral Bow (median)", lambda m: f"{m['lateral_bow']['median'] * 100:.2f}%")
    row("Peak Speed (median px/s)", lambda m: f"{m['peak_v_px_s']['median']:.0f}")
    row("Fitts's Law R^2", lambda m: f"{m['fitts_r2']:.3f}")
    row("Tremor 8-12Hz / 20-50Hz", lambda m: f"{m['tremor_8_12hz_ratio']:.2f}x")
    row("Corrective Submovement", lambda m: f"{m['corrective_submovement_rate'] * 100:.1f}%")
    row("Typing IKI CV", lambda m: f"{m['typing_iki_cv']:.3f}")
    row("Typing Typo Rate", lambda m: f"{m['typing_typo_rate'] * 100:.2f}%")
    row("Cohort Min Trait Distance", lambda m: f"{m['population_min_trait_distance']:.3f}")
    lines.append("-" * 82)
    row("Human-Likeness Score (/100)", lambda m: f"{m['overall_human_likeness_score']:.1f}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="human-kinematics",
        description="Pure-math human neuromotor trajectory & keystroke dynamics research toolkit.",
    )
    parser.add_argument(
        "--tezer",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    sub = parser.add_subparsers(dest="command")

    # bench
    p_bench = sub.add_parser("bench", help="Benchmark Linear, WindMouse, and Sigma-Lognormal v4.")
    p_bench.add_argument("--reaches", type=int, default=60, help="Number of paired reaches (default: 60).")
    p_bench.add_argument("--personas", type=int, default=8, help="Number of subjects (default: 8).")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON.")

    # simulate
    p_sim = sub.add_parser("simulate", help="Simulate a single point-to-point reach.")
    p_sim.add_argument("--model", choices=MODELS, default="sigma_lognormal_v4")
    p_sim.add_argument("--from", dest="start", type=_parse_point, required=True, help="Start x,y.")
    p_sim.add_argument("--to", dest="end", type=_parse_point, required=True, help="Target x,y.")
    p_sim.add_argument("--persona", default="subject_01", help="Subject identifier.")
    p_sim.add_argument("--version", default="v4", help="Frozen version spec (v1..v6).")
    p_sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_sim.add_argument("--poll-hz", type=float, default=500.0, help="Device poll rate in Hz.")
    p_sim.add_argument("--target-width", type=float, default=40.0, help="Fitts target width in px.")
    p_sim.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON.")

    # type
    p_type = sub.add_parser("type", help="Simulate a 1/f keystroke dynamics timing plan.")
    p_type.add_argument("text", help="Text to synthesize.")
    p_type.add_argument("--persona", default="subject_01", help="Subject identifier.")
    p_type.add_argument("--version", default="v4", help="Frozen version spec (v1..v6).")
    p_type.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_type.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON.")

    # grade
    p_grade = sub.add_parser(
        "grade",
        help="Grade a JSON/CSV pointer trajectory against 6 biomechanical checks.",
    )
    p_grade.add_argument(
        "trace_file",
        nargs="?",
        default=None,
        help="Path to a JSON/CSV pointer trace file, or '-' to read from stdin.",
    )
    p_grade.add_argument(
        "--demo-compare",
        action="store_true",
        default=False,
        help="Compare linear_robot, windmouse, and sigma_lognormal_v4 side by side.",
    )
    p_grade.add_argument(
        "--target-width",
        type=float,
        default=DEMO_TARGET_WIDTH,
        help="Fitts target width in px for ID calculation (default: 40).",
    )
    p_grade.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for --demo-compare (default: 42).",
    )
    p_grade.add_argument(
        "--poll-hz",
        type=float,
        default=500.0,
        help="Device poll rate in Hz for --demo-compare (default: 500).",
    )
    p_grade.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON.")

    # lab
    p_lab = sub.add_parser("lab", help="Run the local Motion Lab HTTP server.")
    p_lab.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST}).")
    p_lab.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT}).")

    # about (also supports hidden --tezer)
    p_about = sub.add_parser("about", help="Show package version and citation metadata.")
    p_about.add_argument("--tezer", action="store_true", default=False, help=argparse.SUPPRESS)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "tezer", False):
        print(_TEZER_BANNER)
        return 0

    if args.command == "bench":
        report = benchmark_models(
            n_reaches=args.reaches, n_personas=args.personas, seed=args.seed
        )
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            print(_format_bench_table(report))
        return 0

    if args.command == "simulate":
        result = simulate_single_reach(
            args.model,
            args.start,
            args.end,
            persona_id=args.persona,
            version=args.version,
            seed=args.seed,
            poll_hz=args.poll_hz,
            target_width=args.target_width,
        )
        if args.as_json:
            print(json.dumps(result, indent=2))
        else:
            m = result["metrics"]
            print(
                f"model={result['model']}  points={m['n_points']}  "
                f"duration={m['duration_s']:.3f}s  path_ratio={m['path_ratio']:.4f}  "
                f"t_peak={m['t_peak']:.3f}  peak_v={m['peak_v_px_s']:.0f}px/s  "
                f"bow={m['lateral_bow'] * 100:.2f}%  tremor_ratio={m['tremor_8_12hz_ratio']:.2f}x"
            )
        return 0

    if args.command == "type":
        result = simulate_typing(
            args.text, persona_id=args.persona, seed=args.seed, version=args.version
        )
        if args.as_json:
            print(json.dumps(result, indent=2))
        else:
            m = result["metrics"]
            print(
                f"committed={result['committed_text']!r}  events={m['n_events']}  "
                f"duration={m['duration_s']:.2f}s  wpm={m['wpm']:.1f}  "
                f"iki_cv={m['iki_cv']:.3f}  rollover={m['rollover_rate'] * 100:.1f}%  "
                f"errors={m['error_count']}"
            )
        return 0

    if args.command == "grade":
        if args.demo_compare:
            comparison = grade_demo_comparison(seed=args.seed, poll_hz=args.poll_hz)
            if args.as_json:
                print(json.dumps(comparison, indent=2))
            else:
                print(format_demo_comparison(comparison))
            return 0

        if not args.trace_file:
            print(
                "error: specify a trace_file (or '-' for stdin) or pass --demo-compare",
                file=sys.stderr,
            )
            return 2

        try:
            if args.trace_file == "-":
                points = parse_trace_payload(sys.stdin.read(), suffix="")
            else:
                points = load_trace_file(args.trace_file)
            grade_result = grade_trajectory(points, target_width=args.target_width)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if args.as_json:
            print(json.dumps(grade_result, indent=2))
        else:
            print(format_grade_report(grade_result))
        return 0

    if args.command == "lab":
        run_server(host=args.host, port=args.port)
        return 0

    if args.command == "about":
        print("human-kinematics 1.0.0 — Plamondon Sigma-Lognormal & 1/f HCI research toolkit")
        return 0

    parser.print_help(sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
